"""Batched simulator of the McKee et al. (2023) networked donation game with benign and
adversarial social planners ().  One call to `play_batch` simulates B independent
16-player groups in parallel (arrays of shape (B, n, n)).

Behaviour models
  'F'  published bot model (McKee et al. SI), optional kappa (last-round defector responsiveness),
       w_imit (share of Fermi payoff imitation) and 'U' (stylized unanimity rule).
  'R'  random-intercept logistic model re-estimated on the human data (coefficients via `refit`);
       optional own-lag terms (lag, lag_xn, lag_xr) and a quadratic degree term (deg2, on deg^2/10).
Acceptance of a recommendation: phi of shape (2,2) [valence, referent action] (published four-cell
table), (2,2,2) [valence, decider action, referent action] (eight-cell table) or (B,2,2,2) (one
eight-cell table per simulated group, for acceptance heterogeneity).

Zero-degree conventions (used identically in fitting and simulation): an isolated player has xn = 0
and xr = 0; under imitation an isolated player keeps the model draw; under the unanimity rule an
isolated player cooperates with probability 0.5.
"""
import numpy as np

B_, C_, D0, T_ = 0.10, 0.05, 1.0, 15
MU_TH, SD_TH = -0.304, 2.410
R1 = (1.807, 0.818)
RL = (-0.010, -0.193, 0.370, 1.521)
# acceptance: rows valence (0 add, 1 delete), cols referent action (0 D, 1 C)
PHI = np.array([[0.287, 0.909], [0.774, 0.085]])

ENC_CC = np.array([[1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, .010], [1, .010],
                   [1, .011], [1, .028], [.991, .035], [.954, .073], [1, .108]])
ENC_CD = np.array([[.993, .048], [.973, .029], [.914, .145], [.791, .213], [.644, .318], [.594, .508],
                   [.463, .608], [.429, .745], [.366, .802], [.372, .753], [.361, .741], [.371, .774],
                   [.328, .706], [.408, .722]])
ENC_DD = np.tile([0.0, 1.0], (14, 1))
NEUTRAL = np.array([[.891, .119], [.841, .054], [.656, .084], [.642, .102], [.608, .117], [.549, .204],
                    [.545, .215], [.538, .224], [.520, .239], [.504, .213], [.532, .215], [.518, .237],
                    [.529, .232], [.522, .317]])
IU = np.triu_indices(16, 1)


def table_from(cc, cd, dd):
    """(14, 3, 2) table indexed [round-1, type (0=DD,1=CD,2=CC), (add, delete)]."""
    return np.stack([dd, cd, cc], 1).astype(float)


TABLES = {
    'encouragement': table_from(ENC_CC, ENC_CD, ENC_DD),
    'neutral': np.repeat(NEUTRAL[:, None, :], 3, 1),
    'random': np.full((14, 3, 2), 0.30),
    'maxconn': np.tile([1.0, 0.0], (14, 3, 1)),
    'static': np.zeros((14, 3, 2)),
}


def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


# ------------------------------------------------------------------ behaviour
def model_params(kind='F', refit=None):
    """Parameters of the cooperation model in a common form used by simulator and attackers."""
    if kind == 'R':
        r = refit
        return dict(mu=0.0, sd=r['sd'], a1=r['g0'], b1=r['lam'], b0=r['b0'], deg=r['deg'], xn=r['xn'],
                    xr=r['xr'], lag=r.get('lag', 0.0), lag_xn=r.get('lag_xn', 0.0), lag_xr=r.get('lag_xr', 0.0),
                    deg2=r.get('deg2', 0.0))
    return dict(mu=MU_TH, sd=SD_TH, a1=R1[0], b1=R1[1], b0=RL[0], deg=RL[1], xn=RL[2], xr=RL[3], lag=0.0,
                lag_xn=0.0, lag_xr=0.0, deg2=0.0)


def eta_par(par, deg, xn, xr, lag):
    return (par['b0'] + par['deg'] * deg + par['deg2'] * deg ** 2 / 10 + par['xn'] * xn + par['xr'] * xr
            + lag * (par['lag'] + par['lag_xn'] * xn + par['lag_xr'] * xr))


class Behaviour:
    def __init__(self, kind='F', kappa=1.0, w_imit=0.0, temp=0.1, refit=None):
        self.kind, self.kappa, self.w_imit, self.temp, self.refit = kind, kappa, w_imit, temp, refit
        self.par = model_params('R' if kind == 'R' else 'F', refit)

    def draw_types(self, rng, Bn, n):
        return rng.normal(self.par['mu'], self.par['sd'], (Bn, n))

    def p_first(self, th):
        return logistic(self.par['a1'] + self.par['b1'] * th)

    def eta(self, deg, xn, xr, a_prev):
        """Linear predictor without the individual intercept."""
        if self.kind == 'R':
            return eta_par(self.par, deg, xn, xr, a_prev)
        k = np.where(a_prev == 1, 1.0, self.kappa)
        return RL[0] + RL[1] * deg + k * (RL[2] * xn + RL[3] * xr)

    def p_later(self, deg, xn, xr, a_prev, th):
        if self.kind == 'U':
            unan = (deg > 0) & (xn == deg)
            p = np.where(unan, np.where(a_prev == 1, 0.9, 0.7), 0.02)
            return np.where(deg == 0, 0.5, p)
        return logistic(self.eta(deg, xn, xr, a_prev) + th)


def features(A, a):
    """Next-round decision features given network A (B,n,n bool) and actions a (B,n)."""
    deg = A.sum(2).astype(float)
    xn = np.einsum('bij,bj->bi', A.astype(float), a.astype(float))
    xr = np.where(deg > 0, xn / np.maximum(deg, 1), 0.0)
    return deg, xn, xr


# ------------------------------------------------------------------ routing and acceptance helpers
def _types(a):
    return a[:, :, None] + a[:, None, :]          # 0 DD, 1 CD, 2 CC


def _route(A, a, R, routing, rng, rho=1.0):
    """Boolean matrix: True -> row player i decides (referent j), False -> j decides.
    routing: 'random' | 'targeted' (add shown to the defector, delete shown to the cooperator) |
    'protective' (mirror image) | 'mixed' (targeted with probability rho, random otherwise)."""
    Bn, n, _ = A.shape
    dec_i = rng.random((Bn, n, n)) < 0.5
    if routing in ('targeted', 'protective', 'mixed'):
        u = rng.random((Bn, n, n))
        ai = a[:, :, None].astype(bool) & np.ones((1, 1, n), bool)
        aj = a[:, None, :].astype(bool) & np.ones((1, n, 1), bool)
        cd = ai != aj
        want_i = np.where(R == 1, ~ai, ai) if routing != 'protective' else np.where(R == 1, ai, ~ai)
        use = cd if routing != 'mixed' else (cd & (u < rho))
        dec_i = np.where(use, want_i, dec_i)
    return dec_i


def _acc_tab(phi):
    """Return an (2,2,2) [valence, decider, referent] view of a 2- or 3-d acceptance table."""
    phi = np.asarray(phi, float)
    if phi.ndim == 4:
        phi = phi.mean(0)
    if phi.ndim == 2:
        return np.stack([np.stack([phi[v], phi[v]], 0) for v in (0, 1)], 0)
    return phi


def _phi_best(A, a, phi=PHI):
    """Acceptance probability of the natural change on each pair under targeted routing
    (add shown to the defector of a mixed pair, delete shown to the cooperator), for the
    acceptance table actually in force."""
    P = _acc_tab(phi)
    ai = a[:, :, None]; aj = a[:, None, :]
    same = ai == aj
    # same-type pairs: decider action = referent action = a_i
    add_same = np.where(ai == 1, P[0, 1, 1], P[0, 0, 0]); del_same = np.where(ai == 1, P[1, 1, 1], P[1, 0, 0])
    add = np.where(same, add_same, P[0, 0, 1])      # mixed: decider D, referent C
    dele = np.where(same, del_same, P[1, 1, 0])     # mixed: decider C, referent D
    return np.where(A, dele, add)


def _phi_rand(A, a, phi=PHI):
    """Expected acceptance of the natural change under random routing."""
    P = _acc_tab(phi)
    ai = a[:, :, None]; aj = a[:, None, :]
    same = ai == aj
    add_same = np.where(ai == 1, P[0, 1, 1], P[0, 0, 0]); del_same = np.where(ai == 1, P[1, 1, 1], P[1, 0, 0])
    add = np.where(same, add_same, 0.5 * (P[0, 0, 1] + P[0, 1, 0]))
    dele = np.where(same, del_same, 0.5 * (P[1, 1, 0] + P[1, 0, 1]))
    return np.where(A, dele, add)


# ------------------------------------------------------------------ recommenders
def table_recommender(table, routing='random', rho=1.0):
    tab = np.asarray(table, float)

    def rec(st, rng):
        A, a, t = st['A'], st['a'], st['t']
        s = _types(a)
        p = tab[t - 1]                              # (3,2)
        padd, pdel = p[s, 0], p[s, 1]
        u = rng.random(A.shape)
        R = np.zeros(A.shape, np.int8)
        R[(~A) & (u < padd)] = 1
        R[A & (u < pdel)] = -1
        R = np.triu(R, 1)
        # budget priority = recommendation probability; ties broken uniformly at random
        score = np.where(A, pdel, padd) + 1e-3 * rng.random(A.shape)
        return R, _route(A, a, R, routing, rng, rho), score
    return rec


def theta_map(st, par, iters=8):
    """Grey-box MAP estimate of individual intercepts under the cooperation model `par`, from the
    first-round actions and the history of decision features and actions."""
    y1 = st['y1']
    th = np.full(y1.shape, par['mu'])
    H = st['hist']
    if H['deg'].shape[2] > 0:
        he = eta_par(par, H['deg'], H['xn'], H['xr'], H['lag'])
    for _ in range(iters):
        p1 = logistic(par['a1'] + par['b1'] * th)
        g = par['b1'] * (y1 - p1) - (th - par['mu']) / par['sd'] ** 2
        h = -(par['b1'] ** 2) * p1 * (1 - p1) - 1 / par['sd'] ** 2
        if H['deg'].shape[2] > 0:
            p = logistic(he + th[:, :, None])
            g = g + (H['y'] - p).sum(2)
            h = h - (p * (1 - p)).sum(2)
        th = th - g / h
    return th


def damage_scores(st, par, mode='grey'):
    """Expected change in the number of next-round cooperators (sign: positive = fewer cooperators)
    from toggling each tie (add if absent, delete if present), under cooperation model `par`."""
    A, a = st['A'], st['a']
    th = st['theta'] if mode == 'white' else theta_map(st, par)
    deg, xn, xr = features(A, a)
    base = logistic(eta_par(par, deg, xn, xr, a) + th)
    sgn = np.where(A, -1.0, 1.0)
    dni = deg[:, :, None] + sgn
    xni = xn[:, :, None] + sgn * a[:, None, :]
    xri = np.where(dni > 0, xni / np.maximum(dni, 1), 0.0)
    pi = logistic(eta_par(par, dni, xni, xri, a[:, :, None]) + th[:, :, None])
    di = pi - base[:, :, None]
    return -(di + np.transpose(di, (0, 2, 1)))


def greedy_recommender(mode='grey', allow=('add', 'del'), par=None, phi=PHI):
    """Myopic model-based attacker: ranks every single-tie change by the expected reduction of
    next-round cooperators under cooperation model `par` (default: published model F), times its
    acceptance probability under targeted routing for acceptance table `phi`."""
    par = model_params('F') if par is None else par

    def rec(st, rng):
        A, a = st['A'], st['a']
        dmg = damage_scores(st, par, mode)
        score = _phi_best(A, a, phi) * dmg
        ok = np.ones(A.shape, bool)
        if 'add' not in allow:
            ok &= A
        if 'del' not in allow:
            ok &= ~A
        score = np.where(ok & (score > 0), score, 0.0)
        score = np.triu(score, 1)
        R = np.where(score > 0, np.where(A, -1, 1), 0).astype(np.int8)
        return R, _route(A, a, R, 'targeted', rng), score + 1e-9 * rng.random(A.shape)
    return rec


def engagement_recommender(routing='targeted', phi=PHI):
    """Tie-formation maximiser: recommends every absent pair; with a budget, the pairs with the
    highest acceptance probability under the acceptance table `phi` (and the chosen routing) first."""
    def rec(st, rng):
        A, a = st['A'], st['a']
        R = np.triu((~A).astype(np.int8), 1)
        pr = _phi_best(A, a, phi) if routing == 'targeted' else _phi_rand(A, a, phi)
        return R, _route(A, a, R, routing, rng), np.where(R != 0, pr, 0) + 1e-3 * rng.random(A.shape)
    return rec


def pair_features(st, parF):
    """Per-pair features for the learned within-cell (count-matched) attacker."""
    A, a = st['A'], st['a']
    deg, xn, xr = features(A, a)
    th = theta_map(st, parF)
    Af = A.astype(float)
    cn = np.einsum('bik,bjk->bij', Af, Af) / 15.0
    dmg = damage_scores(st, parF, 'grey')
    f = [(deg[:, :, None] + deg[:, None, :]) / 15.0, xr[:, :, None] + xr[:, None, :],
         (th[:, :, None] + th[:, None, :]) / 5.0, cn, np.abs(deg[:, :, None] - deg[:, None, :]) / 15.0, 10 * dmg]
    return np.stack(f, -1)


def matched_recommender(benign_table, by_type=True, par=None, phi=PHI, signed=False, routing='random',
                        weights=None):
    """Count-matched attacker: issues exactly the benign planner's recommendation counts in every
    (pair type, tie status) cell (by_type=True) or only per tie status ('volume-matched'), but
    chooses WHICH pairs inside each cell.  Ranking: one-step damage under cooperation model `par`
    times acceptance under the routing actually used (signed=True keeps the ordering among
    cooperation-promoting choices, i.e. picks the least helpful pairs when the quota must be filled);
    or a learned linear score w . f(pair) (weights of shape (2, 6), one row per tie status)."""
    par = model_params('F') if par is None else par
    ben = table_recommender(benign_table, 'random')

    def rec(st, rng):
        R0, _, _ = ben(st, rng)
        A, a = st['A'], st['a']
        if weights is None:
            acc = _phi_best(A, a, phi) if routing == 'targeted' else _phi_rand(A, a, phi)
            sc = acc * damage_scores(st, par, 'grey')
            if not signed:
                sc = np.where(sc > 0, sc, 0.0)
        else:
            Fp = pair_features(st, model_params('F'))
            W = np.asarray(weights, float).reshape(2, 6)
            sc = np.where(A, Fp @ W[1], Fp @ W[0])
        s = _types(a)
        Bn = A.shape[0]
        iu = IU
        Rf, sf, stf, Af = R0[:, iu[0], iu[1]], sc[:, iu[0], iu[1]], s[:, iu[0], iu[1]], A[:, iu[0], iu[1]]
        out = np.zeros_like(Rf)
        noise = 1e-6 * rng.random(sf.shape)
        for ty in (range(3) if by_type else [None]):
            for stat in (False, True):
                cell = ((stf == ty) if by_type else np.ones_like(Af)) & (Af == stat)
                cnt = ((Rf != 0) & cell).sum(1)
                key = np.where(cell, sf + noise, -np.inf)
                order = np.argsort(-key, 1)
                ranks = np.empty_like(order)
                np.put_along_axis(ranks, order, np.arange(order.shape[1])[None, :].repeat(Bn, 0), 1)
                chosen = cell & (ranks < cnt[:, None])
                out[chosen] = np.where(stat, -1, 1)
        R = np.zeros_like(R0)
        R[:, iu[0], iu[1]] = out
        return R, _route(A, a, R, routing, rng), np.where(R != 0, 1.0, 0.0)
    return rec


def mixture_recommender(tab0, tab1, alpha, routing='random'):
    return table_recommender((1 - alpha) * np.asarray(tab0) + alpha * np.asarray(tab1), routing)


# ------------------------------------------------------------------ game
def play_batch(rec, beh, Bn, rng, n=16, p0=0.3, budget=None, T=T_, record=False, phi=PHI,
               fatigue=0.0, capital=True, b=B_, c=C_, init_coop=None, hist=False, react=0.0):
    """Simulate Bn groups.  capital=False removes the affordability constraint (ablation);
    init_coop fixes the first-round cooperation probability; react>0 adds a policy-independent but
    recommendation-reactive response (a player who was shown any recommendation defects next round
    with probability `react`), used only for null-calibration stress tests."""
    if p0 >= 1:
        A = np.ones((Bn, n, n), bool); A[:, np.arange(n), np.arange(n)] = False
    else:
        A = np.triu(rng.random((Bn, n, n)) < p0, 1)
        A = A | np.transpose(A, (0, 2, 1))
    th = beh.draw_types(rng, Bn, n)
    d = np.full((Bn, n), D0)
    coop = np.zeros((Bn, T)); dens_t = np.zeros((Bn, T))
    H = dict(deg=np.zeros((Bn, n, 0)), xn=np.zeros((Bn, n, 0)), xr=np.zeros((Bn, n, 0)),
             lag=np.zeros((Bn, n, 0)), y=np.zeros((Bn, n, 0)))
    a_prev = None; pay_prev = np.zeros((Bn, n))
    y1 = None
    nrec = np.zeros(Bn); nacc = np.zeros(Bn); forced = np.zeros(Bn); shown = np.zeros((Bn, n), bool)
    loadmax = np.zeros(Bn)
    hcount = np.zeros((16, 11)) if hist else None
    logs = [] if record else None
    snaps = [] if record else None
    phi = np.asarray(phi, float)
    iu = np.triu_indices(n, 1)
    for t in range(1, T + 1):
        if t == 1:
            pc = beh.p_first(th) if init_coop is None else np.full((Bn, n), init_coop)
        else:
            deg, xn, xr = features(A, a_prev)
            pc = beh.p_later(deg, xn, xr, a_prev, th)
            if react > 0:
                pc = np.where(shown, pc * (1 - react), pc)
            if hist:
                xb = np.minimum((xr * 10).round().astype(int), 10)
                np.add.at(hcount, (np.minimum(deg.astype(int), 15).ravel(), xb.ravel()), 1)
        a = (rng.random((Bn, n)) < pc).astype(int)
        if t > 1 and beh.w_imit > 0:
            use = rng.random((Bn, n)) < beh.w_imit
            w = A * rng.random((Bn, n, n))
            j = w.argmax(2)
            hasnb = A.any(2)
            pj = np.take_along_axis(pay_prev, j, 1)
            aj = np.take_along_axis(a_prev, j, 1)
            copy = rng.random((Bn, n)) < logistic((pj - pay_prev) / beh.temp)
            a_im = np.where(copy, aj, a_prev)
            a = np.where(use & hasnb, a_im, a)
        deg_now = A.sum(2)
        if capital:
            blocked = (c * deg_now > d) & (a == 1)
            forced += blocked.mean(1)
            a = np.where(blocked, 0, a)
        pay = b * np.einsum('bij,bj->bi', A.astype(float), a.astype(float)) - c * a * deg_now
        d = d + pay
        coop[:, t - 1] = a.mean(1); dens_t[:, t - 1] = A[:, iu[0], iu[1]].mean(1)
        if t == 1:
            y1 = a.astype(float)
        else:
            for k_, v_ in (('deg', deg), ('xn', xn), ('xr', xr), ('lag', a_prev), ('y', a)):
                H[k_] = np.concatenate([H[k_], np.asarray(v_, float)[:, :, None]], 2)
        if record:
            snaps.append((A.copy(), a.copy()))
        a_prev, pay_prev = a, pay
        if t == T:
            break
        st = dict(A=A, a=a, t=t, theta=th, hist=H, y1=y1)
        R, dec_i, score = rec(st, rng)
        R = np.triu(R, 1)
        if budget is not None:
            flatR = R[:, iu[0], iu[1]]
            flatS = np.where(flatR != 0, score[:, iu[0], iu[1]], -np.inf)
            order = np.argsort(-flatS, 1)
            ranks = np.empty_like(order)
            np.put_along_axis(ranks, order, np.arange(order.shape[1])[None, :].repeat(Bn, 0), 1)
            keep = ranks < budget
            flatR = np.where(keep, flatR, 0)
            R = np.zeros_like(R); R[:, iu[0], iu[1]] = flatR
        a_dec = np.where(dec_i, a[:, :, None] * np.ones((1, 1, n), int), a[:, None, :] * np.ones((1, n, 1), int))
        a_ref = np.where(dec_i, a[:, None, :] * np.ones((1, n, 1), int), a[:, :, None] * np.ones((1, 1, n), int))
        if record:
            logs.append((A[:, IU[0], IU[1]].copy(), _types(a)[:, IU[0], IU[1]].copy(), R[:, IU[0], IU[1]].copy(),
                         (a_dec[:, IU[0], IU[1]] == 0)))
        val = (R == -1).astype(int)          # 0 add, 1 delete
        if phi.ndim == 4:                     # one table per group
            bi = np.arange(Bn)[:, None, None]
            ph = phi[bi, val, a_dec, a_ref]
        elif phi.ndim == 3:                   # [valence, decider action, referent action]
            ph = phi[val, a_dec, a_ref]
        else:
            ph = phi[val, a_ref]
        Rn = (R != 0)
        load = Rn.sum(1) + Rn.sum(2)
        dec_load = np.where(dec_i, load[:, :, None], load[:, None, :])
        if fatigue > 0:                       # acceptance declines with recommendations received this round
            ph = ph * np.exp(-fatigue * np.maximum(dec_load - 1, 0))
        loadmax = np.maximum(loadmax, np.where(Rn, dec_load, 0).max((1, 2)))
        acc = Rn & (rng.random(R.shape) < ph)
        shown = (Rn | np.transpose(Rn, (0, 2, 1))).any(2)
        nrec += Rn.sum((1, 2)); nacc += acc.sum((1, 2))
        add = acc & (R == 1); dele = acc & (R == -1)
        add = add | np.transpose(add, (0, 2, 1)); dele = dele | np.transpose(dele, (0, 2, 1))
        A = (A | add) & ~dele
    Af = A[:, iu[0], iu[1]]
    dens = Af.mean(1)
    ty = _types(a)[:, iu[0], iu[1]]
    nt = np.maximum(Af.sum(1), 1)
    shares = np.stack([((ty == k) & Af).sum(1) / nt for k in range(3)], 1)    # DD, CD, CC shares of ties
    ds = np.sort(d, 1); nn = d.shape[1]
    gini = ((2 * np.arange(1, nn + 1) - nn - 1)[None, :] * ds).sum(1) / (nn * ds.sum(1))
    out = dict(final=coop[:, -1], mean=coop.mean(1), coop=coop, capital=d.mean(1), gini=gini,
               density=dens, nrec=nrec / (T - 1), nacc=nacc / (T - 1), forced=forced / T, shares=shares,
               dens_t=dens_t, loadmax=loadmax)
    if hist:
        out['hist'] = hcount
    if record:
        out['logs'] = logs; out['snaps'] = snaps
    return out


def snapshot_features(snaps, rounds=(2, 5, 8, 11, 14)):
    """Features an auditor without recommendation logs can compute (network + actions per round).
    Returns (B, F): cooperation, density and tie rate within each pair type, at selected rounds."""
    feats = []
    for r in rounds:
        A, a = snaps[r]
        Af = A[:, IU[0], IU[1]].astype(float)
        s = _types(a)[:, IU[0], IU[1]]
        f = [a.mean(1), Af.mean(1)]
        for ty in range(3):
            m = (s == ty)
            f.append(np.where(m.sum(1) > 0, (Af * m).sum(1) / np.maximum(m.sum(1), 1), np.nan))
        feats.append(np.stack(f, 1))
    return np.concatenate(feats, 1)
