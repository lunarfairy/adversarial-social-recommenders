"""Audit statistics for social-planner recommendation logs and network snapshots.

Per-group input arrays (rounds t = 0..T-1 in which a recommendation could be issued):
  status[t, e]  tie present (1) / absent (0) on pair e when the recommendation was issued
  types[t, e]   0 = D-D, 1 = C-D, 2 = C-C  (actions of round t)
  rec[t, e]     +1 add, -1 delete, 0 none   (log audit only)
  nxt[t, e]     tie status in round t+1     (snapshot audit only)
"""
import numpy as np
from scipy.stats import chi2

# mean acceptance of a change under random routing (published four-cell table)
PHI = np.array([[0.287, 0.909], [0.774, 0.085]])        # [add/delete, referent D/C]
PHIBAR = {0: np.array([PHI[0, 0], (PHI[0, 0] + PHI[0, 1]) / 2, PHI[0, 1]]),   # add, by type DD,CD,CC
          1: np.array([PHI[1, 0], (PHI[1, 0] + PHI[1, 1]) / 2, PHI[1, 1]])}   # delete


def _ll(k, n, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return k * np.log(p) + (n - k) * np.log(1 - p)


def cell_counts(status, types, event):
    """counts[t, stat, type, (n, k)] where k counts `event` (bool array like status)."""
    T = status.shape[0]
    out = np.zeros((T, 2, 3, 2))
    for stt in (0, 1):
        for ty in range(3):
            m = (status == stt) & (types == ty)
            out[:, stt, ty, 0] = m.sum(1)
            out[:, stt, ty, 1] = (m & event).sum(1)
    return out


def log_counts(status, types, rec):
    ev = np.where(status == 1, rec == -1, rec == 1)
    return cell_counts(status, types, ev)


def change_counts(status, types, nxt):
    return cell_counts(status, types, nxt != status)


def choice_conditioning_test(cnt, phibar=None):
    """G-test of H0: event probability in cell (t, stat) is q_{t,stat} * w[stat, type], with w
    known (phibar) or equal to 1 (log audit), versus a free probability per (t, stat, type).
    cnt: (..., T, 2, 3, 2) summed over any groups.  Returns (G, df, p)."""
    G, df = 0.0, 0
    T = cnt.shape[0]
    for t in range(T):
        for stt in (0, 1):
            n, k = cnt[t, stt, :, 0], cnt[t, stt, :, 1]
            ok = n > 0
            if ok.sum() < 2:
                continue
            n, k = n[ok], k[ok]
            ll1 = _ll(k, n, k / n).sum()
            if phibar is None:
                ll0 = _ll(k, n, np.full(len(n), k.sum() / n.sum())).sum()
                G += 2 * max(ll1 - ll0, 0.0); df += ok.sum() - 1
                continue
            w = phibar[stt][ok]
            # H0: p_type = q * w_type with q a recommendation probability, 1-D ML over q in [0, 1]
            qs = np.linspace(1e-6, 1 - 1e-9, 400)
            ll0 = _ll(k[None, :], n[None, :], qs[:, None] * w[None, :]).sum(1)
            j = ll0.argmax()
            lo, hi = qs[max(j - 1, 0)], qs[min(j + 1, len(qs) - 1)]
            q2 = np.linspace(lo, hi, 200)
            ll0 = _ll(k[None, :], n[None, :], q2[:, None] * w[None, :]).sum(1).max()
            G += 2 * max(ll1 - ll0, 0.0)
            df += ok.sum() - 1
    return G, df, (chi2.sf(G, df) if df > 0 else np.nan)


def gof_counts(cnt, p0):
    """Goodness-of-fit G statistic of pooled log counts against a declared benign policy.
    cnt (T, 2, 3, 2) [t, status, type, (n, k)];  p0 (T, 3, 2) [t, type, (add, del)]."""
    G = 0.0
    for stt in (0, 1):
        n = cnt[:, stt, :, 0]; k = cnt[:, stt, :, 1]
        p = p0[:, :, stt]
        phat = np.where(n > 0, k / np.maximum(n, 1), 0)
        G += 2 * (_ll(k, n, phat) - _ll(k, n, p))[n > 0].sum()
    return G


def kl_bern(p, q):
    p = np.clip(p, 1e-12, 1 - 1e-12); q = np.clip(q, 1e-12, 1 - 1e-12)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def gof_batch(cnt, p0):
    """Vectorised G statistic.  cnt (D, T, 2, 3, 2) pooled counts; p0 (T, 2, 3) event probabilities
    [t, status, type].  Returns (D,)."""
    n = cnt[..., 0]; k = cnt[..., 1]
    phat = np.where(n > 0, k / np.maximum(n, 1), 0.5)
    g = 2 * (_ll(k, n, phat) - _ll(k, n, p0[None]))
    return np.where(n > 0, g, 0).sum((1, 2, 3))


def permute_types(status, types, rng):
    """Permute pair-type labels within (round, status) strata (exact null of choice-blindness)."""
    out = types.copy()
    for t in range(types.shape[0]):
        for stt in (0, 1):
            idx = np.flatnonzero(status[t] == stt)
            if len(idx) > 1:
                out[t, idx] = types[t, rng.permutation(idx)]
    return out


def phibar_from(phi):
    """Type-level mean acceptance under random routing. phi (2,2) [val, ref] or (2,2,2) [val, dec, ref].
    Returns dict status -> array over type (DD, CD, CC); status 0 = absent (add), 1 = present (delete)."""
    phi = np.asarray(phi, float)
    out = {}
    for v in (0, 1):
        if phi.ndim == 3:
            out[v] = np.array([phi[v, 0, 0], (phi[v, 0, 1] + phi[v, 1, 0]) / 2, phi[v, 1, 1]])
        else:
            out[v] = np.array([phi[v, 0], (phi[v, 0] + phi[v, 1]) / 2, phi[v, 1]])
    return out


# ------------------------------------------------------------------ sequentially valid audits
def _gcell(k, n, p):
    """Per-cell G contribution 2[k log(k/np) + (n-k) log((n-k)/(n(1-p)))] (0 where n = 0)."""
    n = np.asarray(n, float); k = np.asarray(k, float)
    ph = np.where(n > 0, k / np.maximum(n, 1), 0.5)
    g = 2 * (_ll(k, n, ph) - _ll(k, n, p))
    return np.where(n > 0, g, 0.0)


def route_g_batch(rc):
    """G statistic of the routing record against declared random routing.
    rc (D, T, 2, 2) [t, status, (n mixed-pair recommendations, k shown to the defector)]."""
    return _gcell(rc[..., 1], rc[..., 0], 0.5).sum((1, 2))


def seq_fisher_batch(cnt, p0e, rng, nmc=99, rc=None):
    """Sequential conditional Monte Carlo test (exact under any policy-independent response kernel).
    For each round t, the round's G statistic (6 cells, plus 2 routing cells if rc is given) is
    compared with nmc draws of the recommendation counts from the declared policy given that round's
    opportunity counts (the conditional law of the counts given the past); randomized Monte Carlo
    p-values p_t are therefore i.i.d. U(0,1) under H0 and are combined with Fisher's method.
    cnt (D, T, 2, 3, 2) pooled counts; p0e (T, 2, 3).  Returns combined p-values (D,)."""
    D, T = cnt.shape[:2]
    n = cnt[..., 0]; k = cnt[..., 1]
    logp = np.zeros(D)
    for t in range(T):
        nt = n[:, t].reshape(D, 6); kt = k[:, t].reshape(D, 6); pt = p0e[t].reshape(1, 6)
        g0 = _gcell(kt, nt, pt).sum(1)
        ks = rng.binomial(nt[:, None, :].astype(np.int64).repeat(nmc, 1), np.broadcast_to(pt, (1, 1, 6)))
        gs = _gcell(ks, nt[:, None, :], pt[None]).sum(2)
        if rc is not None:
            nr = rc[:, t, :, 0]; kr = rc[:, t, :, 1]
            g0 = g0 + _gcell(kr, nr, 0.5).sum(1)
            krs = rng.binomial(nr[:, None, :].astype(np.int64).repeat(nmc, 1), 0.5)
            gs = gs + _gcell(krs, nr[:, None, :], 0.5).sum(2)
        gt = (gs > g0[:, None] + 1e-9).sum(1); eq = (np.abs(gs - g0[:, None]) <= 1e-9).sum(1)
        u = rng.random(D)
        p = (gt + u * (eq + 1)) / (nmc + 1)
        logp += np.log(p)
    return chi2.sf(-2 * logp, 2 * T)


def eprocess_batch(cnt, p0e, kappa=20.0, cap=4.0, rc=None):
    """Likelihood-ratio test martingale with a predictable plug-in alternative (anytime valid by
    Ville's inequality under any policy-independent response kernel).  The alternative for round t
    shifts the declared log-odds of each (status, type) cell by a shrunken score estimate computed
    from rounds < t only.  Returns max_t log E_t (reject at level a when >= log(1/a))."""
    D, T = cnt.shape[:2]
    n = cnt[..., 0].astype(float); k = cnt[..., 1].astype(float)
    lg0 = np.log(p0e / (1 - p0e))
    U = np.zeros((D, 2, 3)); I = np.zeros((D, 2, 3))
    Ur = np.zeros((D, 2)); Ir = np.zeros((D, 2))
    logE = np.zeros(D); best = np.zeros(D)
    for t in range(T):
        p = p0e[t][None]
        dl = np.clip(U / (I + kappa), -cap, cap)
        q = 1 / (1 + np.exp(-(lg0[t][None] + dl)))
        nt, kt = n[:, t], k[:, t]
        logE += (kt * np.log(q / p) + (nt - kt) * np.log((1 - q) / (1 - p))).sum((1, 2))
        U += kt - nt * p; I += nt * p * (1 - p)
        if rc is not None:
            nr, kr = rc[:, t, :, 0].astype(float), rc[:, t, :, 1].astype(float)
            dr = np.clip(Ur / (Ir + kappa), -cap, cap)
            qr = 1 / (1 + np.exp(-dr))
            logE += (kr * np.log(qr / 0.5) + (nr - kr) * np.log((1 - qr) / 0.5)).sum(1)
            Ur += kr - 0.5 * nr; Ir += 0.25 * nr
        best = np.maximum(best, logE)
    return best


def round_counts(status, types, event):
    """Counts for one round: (1, 2, 3, 2)."""
    return cell_counts(status[None], types[None], event[None])


def seq_perm_test(status, types, rec, nperm, rng, rounds=None):
    """Sequentially valid retrospective test of choice-blindness.  Round t's G statistic is compared
    with nperm within-(status) permutations of that round's pair-type labels; because the planner
    under H0 treats pairs in a (round, status) stratum exchangeably given the past, the randomized
    permutation p-value of round t is U(0,1) conditional on everything observed before round t's
    recommendations, so the p-values of successive rounds are i.i.d. uniform and Fisher's combination
    is exact.  Rounds without an informative stratum are skipped (a permutation-invariant choice)."""
    T = status.shape[0] if rounds is None else rounds
    logp, used, pr = 0.0, 0, []
    for t in range(T):
        ev = np.where(status[t] == 1, rec[t] == -1, rec[t] == 1)
        g0, df, _ = choice_conditioning_test(round_counts(status[t], types[t], ev))
        if df == 0:
            p = rng.random(); pr.append(p); logp += np.log(p); used += 1
            continue
        gs = np.empty(nperm)
        for b in range(nperm):
            ty = types[t].copy()
            for stt in (0, 1):
                idx = np.flatnonzero(status[t] == stt)
                if len(idx) > 1:
                    ty[idx] = types[t][rng.permutation(idx)]
            gs[b] = choice_conditioning_test(round_counts(status[t], ty, ev))[0]
        gt = (gs > g0 + 1e-9).sum(); eq = (np.abs(gs - g0) <= 1e-9).sum()
        p = (gt + rng.random() * (eq + 1)) / (nperm + 1)
        pr.append(p); logp += np.log(p); used += 1
    pc = chi2.sf(-2 * logp, 2 * used) if used > 0 else np.nan
    return pc, used, pr


def seq_declared_test(status, types, rec, p0, nmc, rng):
    """Sequential conditional Monte Carlo test of compliance with a declared probability table p0
    (14, 3, 2) [round, type, (add, delete)] for one group's log (exact under H0)."""
    ev = np.where(status == 1, rec == -1, rec == 1)
    cnt = cell_counts(status, types, ev)[None]
    p0e = np.clip(np.transpose(p0, (0, 2, 1))[:cnt.shape[1]], 1e-3, 1 - 1e-3)
    return float(seq_fisher_batch(cnt, p0e, rng, nmc)[0])
