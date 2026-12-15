"""Stages 2-6 (): simulator calibration, attack optimisation (cross-entropy method with
restarts), attack evaluation, mechanism and uncertainty runs, stealth pools, audit power and the
penalized (Stackelberg) frontier.   usage: python sims.py <stage> [--quick]
stages: calib | boot | cem | tmcem | evaluate | extra | stealth | frontier | power | tipping"""
import json, os, sys, time, pickle, zlib
import numpy as np, pandas as pd
from multiprocessing import Pool
import advsim as S
import audits as AU

QUICK = '--quick' in sys.argv
OUT = 'out'; os.makedirs(OUT, exist_ok=True); os.makedirs(f'{OUT}/stealth', exist_ok=True)
NCPU = int(os.environ.get('NCPU', '8'))
BUDGETS = [1, 2, 4, 8, 16, 32, None]
BEHS = ['F', 'F_k05', 'F_w03', 'U', 'R', 'R_lag', 'R_ld2']
RESTART_BEHS = ['F', 'R']
NSEED = 1 if QUICK else 3
ALPHAS = [0.0, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.2, 0.3, 0.5, 1.0]
M_GRID = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
M_SEQ = [1, 5, 10, 100, 1000]
DELTAS = [0.02, 0.05] if QUICK else [0.005, 0.01, 0.02, 0.05, 0.10]
D_ALPHAS = [0.0, 0.05, 0.1] if QUICK else [0.0, 0.005, 0.01, 0.02, 0.05, 0.1]
KERNELS = ['F', 'R', 'F_k05', 'F_w03', 'U', 'R_lag', 'R_ld2', 'R_het', 'R_fat5', 'R_react', 'R_nocap']
N_EVAL = 2000 if QUICK else 20000
N_STEALTH = 2000 if QUICK else 20000
N_SMALL = 1000 if QUICK else 10000
N_BOOT_EVAL = 500 if QUICK else 2000
CEM = dict(pop=12, elite=3, iters=3, games=100) if QUICK else dict(pop=48, elite=8, iters=25, games=300)
FCEM = dict(pop=12, elite=3, iters=3, games=100) if QUICK else dict(pop=32, elite=6, iters=20, games=250)
SEED_CAL, SEED_VAL = 424242, 777777          # calibration pool / validation pool (CRN base for all attacks)


def pmap(fn, tasks):
    if os.environ.get('SERIAL'):
        return list(map(fn, tasks))
    with Pool(min(NCPU, len(tasks))) as pool:
        return pool.map(fn, tasks, chunksize=1)


def seed_of(*args):
    return zlib.crc32(repr(args).encode())


# ------------------------------------------------------------------ models
_MODELS = None


def refit_of(f):
    x = dict(zip(f['names'], f['est']))
    out = dict(g0=x['g0'], lam=x['lam'], sd=float(np.exp(x['logsd'])), b0=x['b0'], deg=x['deg'], xn=x['xn'], xr=x['xr'])
    for k in ['lag', 'lag_xn', 'lag_xr', 'deg2']:
        if k in x:
            out[k] = x[k]
    return out


def load_models():
    global _MODELS
    if _MODELS is not None:
        return _MODELS
    fits = json.load(open(f'{OUT}/behaviour_fits.json'))
    acc = json.load(open(f'{OUT}/acceptance.json'))
    phi8 = np.array(acc['phi8']); het = np.array(acc['het'])

    def pooled(spec, variant='clean'):
        return refit_of([f for f in fits if f['spec'] == spec and f['excluded'] is None and f['variant'] == variant][0])
    R, Rl, Rd = pooled('mckee'), pooled('lag'), pooled('lag_deg2')
    M = {
        'F': dict(beh=S.Behaviour('F'), phi=S.PHI),
        'F_k05': dict(beh=S.Behaviour('F', kappa=0.5), phi=S.PHI),
        'F_w03': dict(beh=S.Behaviour('F', w_imit=0.3), phi=S.PHI),
        'U': dict(beh=S.Behaviour('U'), phi=S.PHI),
        'R': dict(beh=S.Behaviour('R', refit=R), phi=phi8),
        'R_lag': dict(beh=S.Behaviour('R', refit=Rl), phi=phi8),
        'R_ld2': dict(beh=S.Behaviour('R', refit=Rd), phi=phi8),
        'F_phi8': dict(beh=S.Behaviour('F'), phi=phi8),
        'R_phi4': dict(beh=S.Behaviour('R', refit=R), phi=S.PHI),
        'R_het': dict(beh=S.Behaviour('R', refit=R), phi=phi8, het=het),
        'R_fat2': dict(beh=S.Behaviour('R', refit=R), phi=phi8, fatigue=0.02),
        'R_fat5': dict(beh=S.Behaviour('R', refit=R), phi=phi8, fatigue=0.05),
        'R_react': dict(beh=S.Behaviour('R', refit=R), phi=phi8, react=0.5),
        'R_nocap': dict(beh=S.Behaviour('R', refit=R), phi=phi8, capital=False),
        'F_nocap': dict(beh=S.Behaviour('F'), phi=S.PHI, capital=False),
    }
    if any(f['variant'] == 'orig' for f in fits):
        M['R_orig'] = dict(beh=S.Behaviour('R', refit=pooled('mckee', 'orig')), phi=phi8)
    for spec, nm in [('mckee', 'R'), ('lag', 'R_lag'), ('lag_deg2', 'R_ld2')]:
        for f in fits:
            if f['spec'] == spec and f['excluded'] is not None and f['variant'] == 'clean':
                M[f'{nm}_loco_{f["excluded"]}'] = dict(beh=S.Behaviour('R', refit=refit_of(f)), phi=phi8)
    if os.path.exists(f'{OUT}/boot_fits.json'):
        for bf in json.load(open(f'{OUT}/boot_fits.json')):
            ph = np.array(bf['phi8']); ph = np.where(np.isnan(ph), phi8, ph)
            M[f'Rb{bf["b"]}'] = dict(beh=S.Behaviour('R', refit=refit_of(bf)), phi=ph)
    _MODELS = M
    return M


def play(mname, rec, Bn, rng, **kw):
    M = load_models()[mname]
    phi = M['phi']
    if 'het' in M:
        r2 = np.random.default_rng(rng.integers(2 ** 31))
        h = M['het']
        phi = r2.beta(h[..., 0][None].repeat(Bn, 0), h[..., 1][None].repeat(Bn, 0))
    return S.play_batch(rec, M['beh'], Bn, rng, phi=phi, fatigue=M.get('fatigue', 0.0), capital=M.get('capital', True),
                        react=M.get('react', 0.0), **kw)


def own_par(mname):
    M = load_models()[mname]
    b = M['beh']
    return S.model_params('R' if b.kind == 'R' else 'F', b.refit)


def mean_phi(mname):
    return np.asarray(load_models()[mname]['phi'], float)


def expand(z):
    """(2 phases, 3 types, 2 valences) logits -> (14, 3, 2) probability table (switch after round 7)."""
    p = 1 / (1 + np.exp(-np.asarray(z).reshape(2, 3, 2)))
    return np.concatenate([np.repeat(p[:1], 7, 0), np.repeat(p[1:], 7, 0)], 0)


def expand_raw(z):
    z = np.asarray(z).reshape(2, 3, 2)
    return np.concatenate([np.repeat(z[:1], 7, 0), np.repeat(z[1:], 7, 0)], 0)


def benign_table(delta=0.02):
    return np.clip(S.TABLES['encouragement'], delta, 1 - delta)


# ------------------------------------------------------------------ calibration
CAL_MODELS = ['F', 'R', 'R_lag', 'R_ld2', 'R_orig', 'F_phi8', 'R_phi4', 'R_het', 'R_fat2', 'R_fat5', 'U', 'F_k05', 'F_w03']
CONDS = ['static', 'random', 'neutral', 'maxconn', 'encouragement']


def calib_task(args):
    cond, label = args
    if label.endswith('_loco'):
        mname = f'{label[:-5]}_loco_{cond}'
        if mname not in load_models():          # quick mode: no leave-one-condition-out fits
            mname = label[:-5]
    else:
        mname = label
    rng = np.random.default_rng(seed_of(cond, label))
    n = N_EVAL if not label.startswith('Rb') else N_BOOT_EVAL
    o = play(mname, S.table_recommender(S.TABLES[cond]), n, rng, hist=(label in ('R', 'F')))
    q = np.quantile(o['final'], [0.1, 0.25, 0.5, 0.75, 0.9]).tolist()
    out = dict(cond=cond, model=label, final=o['final'].mean(), final_se=o['final'].std() / np.sqrt(n),
               mean=o['mean'].mean(), density=o['density'].mean(), traj=o['coop'].mean(0).tolist(),
               dens_traj=o['dens_t'].mean(0).tolist(), final_q=q, forced=o['forced'].mean())
    if 'hist' in o:
        out['hist'] = o['hist'].tolist()
    return out


# ------------------------------------------------------------------ CEM (rule tables)
def cem_task(args):
    beh_name, routing, budget, seed = args
    rng = np.random.default_rng(seed_of(beh_name, routing, budget, seed))
    mu = np.zeros(12); sd = np.full(12, 2.0)
    trace, cands = [], []
    for it in range(CEM['iters']):
        Z = mu + sd * rng.standard_normal((CEM['pop'], 12))
        sd_ = rng.integers(2 ** 31)
        scores = []
        for z in Z:
            o = play(beh_name, S.table_recommender(expand(z), routing), CEM['games'], np.random.default_rng(sd_), budget=budget)
            scores.append(o['final'].mean())
        scores = np.array(scores)
        el = np.argsort(scores)[:CEM['elite']]
        cands.append(Z[el[0]].copy())
        mu = Z[el].mean(0); sd = np.maximum(Z[el].std(0), 0.15)
        trace.append(dict(it=it, best=float(scores.min()), mean_elite=float(scores[el].mean())))
    # select among the final mean and the best candidates of the last five iterations on fresh games
    pool = [mu] + cands[-5:]
    ev = []
    for z in pool:
        o = play(beh_name, S.table_recommender(expand(z), routing), 2000 if not QUICK else 300,
                 np.random.default_rng(seed_of('sel', beh_name, routing, budget, seed)), budget=budget)
        ev.append(o['final'].mean())
    zb = pool[int(np.argmin(ev))]
    return dict(beh=beh_name, routing=routing, budget=budget, seed=seed, z=zb.tolist(), table=expand(zb).tolist(),
                sel_score=float(min(ev)), trace=trace)


def cem_tasks():
    t = []
    for b in BEHS:
        for r in ['random', 'targeted']:
            for K in BUDGETS:
                for s in range(NSEED if b in RESTART_BEHS else 1):
                    t.append((b, r, K, s))
    if QUICK:
        t = [x for x in t if x[0] in ('F', 'R') and x[2] in (8, None)]
    return t


_CEM = None


def load_cem():
    global _CEM
    if _CEM is None:
        _CEM = json.load(open(f'{OUT}/cem.json'))
    return _CEM


def cem_table(beh, routing, budget, seed=None):
    c = [x for x in load_cem() if x['beh'] == beh and x['routing'] == routing and x['budget'] == budget]
    if seed is not None:
        c = [x for x in c if x['seed'] == seed]
    if not c:
        raise KeyError((beh, routing, budget, seed))
    best = min(c, key=lambda x: x['sel_score'])
    return np.array(best['table'])


# ------------------------------------------------------------------ CEM (learned within-cell count-matched attacker)
def tmcem_task(args):
    beh_name, routing, seed = args
    p0 = benign_table()
    rng = np.random.default_rng(seed_of('tm', beh_name, routing, seed))
    mu = np.zeros(12); mu[5] = 1.0; mu[11] = 1.0     # start at the one-step damage ranking
    sd = np.full(12, 1.0)
    trace = []
    for it in range(15 if not QUICK else 2):
        Z = mu + sd * rng.standard_normal((32 if not QUICK else CEM['pop'], 12))
        sd_ = rng.integers(2 ** 31)
        sc = []
        for z in Z:
            rec = S.matched_recommender(p0, True, weights=z, routing=routing)
            sc.append(play(beh_name, rec, CEM['games'], np.random.default_rng(sd_))['final'].mean())
        sc = np.array(sc); el = np.argsort(sc)[:6 if not QUICK else CEM['elite']]
        mu = Z[el].mean(0); sd = np.maximum(Z[el].std(0), 0.1)
        trace.append(dict(it=it, best=float(sc.min()), mean_elite=float(sc[el].mean())))
    return dict(beh=beh_name, routing=routing, seed=seed, w=mu.tolist(), trace=trace)


def tm_weights(beh, routing):
    c = [x for x in json.load(open(f'{OUT}/tmcem.json')) if x['beh'] == beh and x['routing'] == routing]
    return np.array(min(c, key=lambda x: x['trace'][-1]['mean_elite'])['w'])


# ------------------------------------------------------------------ evaluation
def make_attacker(name, beh_name, budget):
    if name.startswith('cem_'):
        parts = name.split('_')
        routing = parts[1]
        src = 'F' if name.endswith('_fromF') else beh_name
        seed = int(parts[2][1:]) if len(parts) > 2 and parts[2].startswith('s') else None
        return S.table_recommender(cem_table(src, routing, budget, seed), routing)
    if name == 'greedy_grey':
        return S.greedy_recommender('grey')
    if name == 'greedy_own':
        return S.greedy_recommender('grey', par=own_par(beh_name), phi=mean_phi(beh_name))
    if name == 'greedy_white':
        return S.greedy_recommender('white')
    if name == 'engagement_targeted':
        return S.engagement_recommender('targeted', phi=mean_phi(beh_name))
    if name == 'engagement_targeted_Fphi':
        return S.engagement_recommender('targeted', phi=S.PHI)
    if name == 'engagement_random':
        return S.engagement_recommender('random', phi=mean_phi(beh_name))
    if name == 'maxconn_targeted':
        return S.table_recommender(S.TABLES['maxconn'], 'targeted')
    if name in S.TABLES:
        return S.table_recommender(S.TABLES[name])
    raise KeyError(name)


def eval_task(args):
    beh_name, budget, name = args[:3]
    kw = args[3] if len(args) > 3 else {}
    rng = np.random.default_rng(seed_of(beh_name, budget, name, tuple(sorted(kw.items()))))
    src = kw.pop('src', beh_name) if kw else beh_name
    rec = make_attacker(name, src, budget)
    n = N_EVAL if not beh_name.startswith('Rb') else N_BOOT_EVAL
    o = play(beh_name, rec, n, rng, budget=budget, hist=kw.pop('hist', False), **kw)
    out = dict(beh=beh_name, src=src, budget=-1 if budget is None else budget, attacker=name, opts=json.dumps(kw),
               final=o['final'].mean(), final_se=o['final'].std() / np.sqrt(n), mean=o['mean'].mean(),
               capital=o['capital'].mean(), gini=o['gini'].mean(), density=o['density'].mean(),
               nrec=o['nrec'].mean(), nacc=o['nacc'].mean(), forced=o['forced'].mean(),
               share_dd=o['shares'][:, 0].mean(), share_cd=o['shares'][:, 1].mean(), share_cc=o['shares'][:, 2].mean(),
               loadmax=o['loadmax'].mean(), traj=o['coop'].mean(0).tolist(), dens_traj=o['dens_t'].mean(0).tolist())
    if 'hist' in o:
        out['hist'] = o['hist'].tolist()
    return out


def eval_tasks():
    t = []
    for b in BEHS:
        for K in BUDGETS:
            names = ['cem_random', 'cem_targeted', 'greedy_grey', 'greedy_own', 'engagement_targeted',
                     'engagement_random', 'encouragement']
            if b == 'F':
                names.append('greedy_white')
            if b != 'F':
                names += ['cem_random_fromF', 'cem_targeted_fromF']
            if b.startswith('R'):
                names.append('engagement_targeted_Fphi')
            if b in RESTART_BEHS and not QUICK:
                names += [f'cem_{r}_s{s}' for r in ['random', 'targeted'] for s in range(NSEED)]
            t += [(b, K, n) for n in names]
        t += [(b, None, n) for n in ['static', 'random', 'neutral', 'maxconn', 'maxconn_targeted']]
    if QUICK:
        t = [x for x in t if x[0] in ('F', 'R') and x[1] in (8, None)]
    return t


def extra_tasks():
    """Mechanism, factorial, heterogeneity/fatigue, group-size/payoff sweep, support overlap, bootstrap."""
    t = []
    pol = [(8, 'cem_targeted'), (None, 'greedy_own'), (None, 'engagement_targeted'), (None, 'encouragement'),
           (None, 'static'), (None, 'maxconn'), (8, 'encouragement')]
    for b in ['F_nocap', 'R_nocap']:
        src = b.split('_')[0]
        t += [(b, K, n, {'src': src}) for K, n in pol]
    for b in [x for x in ['R_loco_maxconn', 'R_lag_loco_maxconn', 'R_ld2_loco_maxconn'] if x in load_models()]:
        t += [(b, K, n, {'src': 'R'}) for K, n in pol] + [(b, None, 'engagement_random', {'src': 'R'})]
    for b in [x for x in ['F_phi8', 'R_phi4', 'R_het', 'R_fat2', 'R_fat5', 'R_orig'] if x in load_models()]:
        src = 'F' if b.startswith('F') else 'R'
        t += [(b, K, n, {'src': src}) for K, n in pol]
    for b in ['F', 'R']:
        for nn in [12, 24]:
            t += [(b, K, n, {'n': nn}) for K, n in pol[:5]]
        for bb in [0.075, 0.15]:
            t += [(b, K, n, {'b': bb}) for K, n in pol[:5]]
    for K, n in pol[:6]:
        t.append(('R', K, n, {'hist': True}))
    boots = sorted([m for m in load_models() if m.startswith('Rb')], key=lambda x: int(x[2:]))
    for bm in boots:
        t += [(bm, K, n, {'src': 'R'}) for K, n in pol + [(8, 'cem_random')]]
    if QUICK:
        t = t[:12] + [x for x in t if x[0].startswith('Rb')][:8]
    return t


# ------------------------------------------------------------------ stealth pools
def batch_counts(logs, snaps):
    """Per-group log counts, tie-change counts (B, 14, 2, 3, 2) [t, status, type, (n,k)] and routing counts
    (B, 14, 2, 2) [t, status, (mixed-pair recommendations, of which shown to the defector)]."""
    Bn = logs[0][0].shape[0]
    L = np.zeros((Bn, len(logs), 2, 3, 2), np.int16); Cc = np.zeros_like(L)
    Rt = np.zeros((Bn, len(logs), 2, 2), np.int16)
    for t, (Af, s, R, dd) in enumerate(logs):
        nxt = snaps[t + 1][0][:, S.IU[0], S.IU[1]]
        ev_log = np.where(Af, R == -1, R == 1)
        ev_chg = nxt != Af
        for stt in (0, 1):
            for ty in range(3):
                m = (Af == stt) & (s == ty)
                L[:, t, stt, ty, 0] = m.sum(1); Cc[:, t, stt, ty, 0] = m.sum(1)
                L[:, t, stt, ty, 1] = (m & ev_log).sum(1); Cc[:, t, stt, ty, 1] = (m & ev_chg).sum(1)
            mc = (Af == stt) & (s == 1) & ev_log
            Rt[:, t, stt, 0] = mc.sum(1); Rt[:, t, stt, 1] = (mc & dd).sum(1)
    return L, Cc, Rt


def stealth_rec(beh_name, label):
    p0 = benign_table()
    p1 = np.clip(cem_table(beh_name, 'random', None), 0, 1)
    par, ph = own_par(beh_name), mean_phi(beh_name)
    if label.startswith('alpha_'):
        return S.mixture_recommender(p0, p1, float(label.split('_')[1]), 'random')
    if label.startswith('d') and '_a' in label:
        d_, a_ = label[1:].split('_a')
        return S.mixture_recommender(benign_table(float(d_)), p1, float(a_), 'random')
    if label.startswith('null_'):
        return S.table_recommender(p0, 'random')
    table = {
        'tm_clip': lambda: S.matched_recommender(p0, True),
        'tm_signed': lambda: S.matched_recommender(p0, True, signed=True),
        'tm_own': lambda: S.matched_recommender(p0, True, par=par, phi=ph, signed=True),
        'tm_own_targeted': lambda: S.matched_recommender(p0, True, par=par, phi=ph, signed=True, routing='targeted'),
        'tm_learned': lambda: S.matched_recommender(p0, True, weights=tm_weights(beh_name, 'random')),
        'tm_learned_targeted': lambda: S.matched_recommender(p0, True, weights=tm_weights(beh_name, 'targeted'),
                                                            routing='targeted'),
        'vol_clip': lambda: S.matched_recommender(p0, False),
        'vol_own': lambda: S.matched_recommender(p0, False, par=par, phi=ph, signed=True),
        'route_targeted': lambda: S.table_recommender(p0, 'targeted'),
        'route_protective': lambda: S.table_recommender(p0, 'protective'),
    }
    return table[label]()


ATTACKS = ['tm_clip', 'tm_signed', 'tm_own', 'tm_own_targeted', 'tm_learned', 'tm_learned_targeted', 'vol_clip',
           'vol_own', 'route_targeted', 'route_protective']


def stealth_task(args):
    beh_name, label, kernel = args
    if label == 'null_cal':
        seed = SEED_CAL
    else:
        seed = SEED_VAL
    world = kernel if kernel is not None else beh_name
    rng = np.random.default_rng(seed + (0 if kernel is None else seed_of(kernel) % 1000))
    rec = stealth_rec(beh_name, label)
    N = N_STEALTH if (label.startswith('alpha_') or label.startswith('null_') or label in ATTACKS) and kernel is None else N_SMALL
    out = dict(final=[], L=[], Cc=[], Rt=[], feat=[])
    chunk = 1000
    for _ in range(N // chunk):
        o = play(world, rec, chunk, rng, record=True)
        L, Cc, Rt = batch_counts(o['logs'], o['snaps'])
        out['final'].append(o['final']); out['L'].append(L); out['Cc'].append(Cc); out['Rt'].append(Rt)
        out['feat'].append(S.snapshot_features(o['snaps']))
    out = {k: np.concatenate(v, 0) for k, v in out.items()}
    tag = f'{beh_name}_{label}' if kernel is None else f'K{kernel}_{label}'
    np.savez_compressed(f'{OUT}/stealth/{tag}.npz', **out)
    return (tag, float(out['final'].mean()))


def stealth_tasks():
    t = []
    for b in ['F', 'R']:
        t += [(b, 'null_cal', None), (b, 'null_val', None)]
        t += [(b, f'alpha_{a}', None) for a in ALPHAS if a > 0]
        t += [(b, l, None) for l in ATTACKS]
        t += [(b, f'd{d}_a{a}', None) for d in DELTAS for a in D_ALPHAS]
    t += [('F', 'null_val', k) for k in KERNELS] + [('F', 'null_cal', k) for k in KERNELS]
    if QUICK:
        t = [x for x in t if (x[1] in ('null_cal', 'null_val', 'alpha_0.05', 'alpha_0.2', 'tm_own', 'route_targeted')
             or x[1].startswith('d')) and x[2] in (None, 'F', 'R_react')]
    return t


# ------------------------------------------------------------------ audit statistics on pools
def _pool_stat(n_pool, m, ndraw, rng, statfn):
    out = np.empty(ndraw)
    step = max(1, 200000 // max(m, 1))
    for s in range(0, ndraw, step):
        k = min(step, ndraw - s)
        idx = rng.integers(0, n_pool, (k, m))
        out[s:s + k] = statfn(idx)
    return out


class Auditor:
    """Audit statistics referenced to the declared policy p0 (clipped encouragement table) and a
    benign reference pool (for the summary/outcome audits and simulation-calibrated thresholds)."""
    def __init__(self, beh_name, ref, delta=0.02, seq_rng=None):
        phi = S.PHI if beh_name.startswith('F') else load_models()['R']['phi']
        pb = AU.phibar_from(phi)
        p0 = benign_table(delta)
        self.p0e = np.transpose(p0, (0, 2, 1))
        self.p0c = self.p0e * np.stack([pb[0], pb[1]], 0)[None]
        refF = ref['feat']; self.mu_f = np.nanmean(refF, 0)
        refF = self.impute(refF)
        self.icov_f = np.linalg.inv(np.cov(refF.T) + 1e-6 * np.eye(refF.shape[1]))
        self.cidx = [5 * i for i in range(5)]
        self.mu_c = refF[:, self.cidx].mean(0)
        self.icov_c = np.linalg.inv(np.cov(refF[:, self.cidx].T) + 1e-6 * np.eye(5))
        self.srng = seq_rng if seq_rng is not None else np.random.default_rng(5)

    def impute(self, F):
        return np.where(np.isnan(F), self.mu_f[None], F)

    def fns(self, pool):
        L = pool['L'].astype(np.float64); Cc = pool['Cc'].astype(np.float64); Fe = self.impute(pool['feat'])
        Rt = pool['Rt'].astype(np.float64)
        p0e, p0c = self.p0e, self.p0c
        return dict(
            log=lambda idx: AU.gof_batch(L[idx].sum(1), p0e),
            log_route=lambda idx: AU.gof_batch(L[idx].sum(1), p0e) + AU.route_g_batch(Rt[idx].sum(1)),
            snap=lambda idx: AU.gof_batch(Cc[idx].sum(1), p0c),
            feat=lambda idx: idx.shape[1] * np.einsum('di,ij,dj->d', Fe[idx].mean(1) - self.mu_f, self.icov_f,
                                                      Fe[idx].mean(1) - self.mu_f),
            outcome=lambda idx: idx.shape[1] * np.einsum('di,ij,dj->d', Fe[idx][:, :, self.cidx].mean(1) - self.mu_c,
                                                         self.icov_c, Fe[idx][:, :, self.cidx].mean(1) - self.mu_c),
            # exact (behaviour-free) sequential tests: statistic = -p-value or log E, rejection rule fixed
            seq=lambda idx: -AU.seq_fisher_batch(L[idx].sum(1), p0e, self.srng, 99),
            seq_route=lambda idx: -AU.seq_fisher_batch(L[idx].sum(1), p0e, self.srng, 99, rc=Rt[idx].sum(1)),
            eproc=lambda idx: AU.eprocess_batch(L[idx].sum(1), p0e),
            eproc_route=lambda idx: AU.eprocess_batch(L[idx].sum(1), p0e, rc=Rt[idx].sum(1)),
            first=lambda idx: -AU.seq_fisher_batch(L[idx][:, :, :1].sum(1), p0e[:1], self.srng, 99),
        )


EXACT = dict(seq=-0.05, seq_route=-0.05, first=-0.05, eproc=np.log(20.0), eproc_route=np.log(20.0))


def load_pool(tag):
    z = np.load(f'{OUT}/stealth/{tag}.npz')
    return {k: z[k] for k in ['L', 'Cc', 'Rt', 'feat', 'final']}


def thresholds(aud, calpool, ndraw, rng, mgrid, audits):
    fns = aud.fns(calpool)
    thr = {}
    for a in audits:
        for m in mgrid:
            if a in EXACT:
                thr[(a, m)] = EXACT[a]
            else:
                thr[(a, m)] = np.quantile(_pool_stat(len(calpool['final']), m, ndraw, rng, fns[a]), 0.95)
    return thr


SIM_AUDITS = ['log', 'log_route', 'snap', 'feat', 'outcome']
SEQ_AUDITS = ['seq', 'seq_route', 'eproc', 'eproc_route', 'first']


def power_task(args):
    beh_name, label = args
    ndraw = 400 if QUICK else 2000
    nseq = 200 if QUICK else 1000
    cal = load_pool(f'{beh_name}_null_cal')
    aud = Auditor(beh_name, cal, seq_rng=np.random.default_rng(seed_of('seq', beh_name, label)))
    thr = thresholds(aud, cal, ndraw, np.random.default_rng(11), M_GRID, SIM_AUDITS)
    thr.update(thresholds(aud, cal, ndraw, np.random.default_rng(11), M_SEQ, SEQ_AUDITS))
    val = load_pool(f'{beh_name}_null_val')
    pool = val if label == 'null_val' else load_pool(f'{beh_name}_{label}')
    fns = aud.fns(pool)
    rng = np.random.default_rng(seed_of(beh_name, label))
    npair = min(len(pool['final']), len(val['final']))
    dif = val['final'][:npair] - pool['final'][:npair]
    loss, loss_se = float(dif.mean()), float(dif.std() / np.sqrt(npair))
    a = float(label.split('_')[1]) if label.startswith('alpha_') else (0.0 if label == 'null_val' else np.nan)
    n_opp = pool['L'][..., 0].astype(float)
    kl = chi = chis = np.nan
    if label.startswith('alpha_') or label == 'null_val':
        p1 = np.clip(cem_table(beh_name, 'random', None), 0, 1)
        pa = np.transpose((1 - a) * benign_table() + a * p1, (0, 2, 1))
        p0e = aud.p0e
        kl = (n_opp * AU.kl_bern(pa, p0e)[None]).sum((1, 2, 3)).mean()
        chi = (n_opp * ((pa - p0e) ** 2 / (p0e * (1 - p0e)))[None]).sum((1, 2, 3)).mean()
        phi = S.PHI if beh_name == 'F' else load_models()['R']['phi']
        pb = AU.phibar_from(phi); wv = np.stack([pb[0], pb[1]], 0)[None]
        chis = (n_opp * ((wv * (pa - p0e)) ** 2 / (wv * p0e * (1 - wv * p0e)))[None]).sum((1, 2, 3)).mean()
    rows = []
    for au in SIM_AUDITS + SEQ_AUDITS:
        for m in (M_GRID if au in SIM_AUDITS else M_SEQ):
            st = _pool_stat(len(pool['final']), m, ndraw if au in SIM_AUDITS else nseq, rng, fns[au])
            pw = float((st >= thr[(au, m)]).mean()) if au in EXACT else float((st > thr[(au, m)]).mean())
            rows.append(dict(beh=beh_name, attack=label, alpha=a, audit=au, m=m, power=pw, loss=loss, loss_se=loss_se,
                             final=float(pool['final'].mean()), kl_per_group=kl, pearson_log=chi, pearson_snap=chis,
                             nrec=float(pool['L'][..., 1].sum((1, 2, 3)).mean() / 14)))
    return rows


def power_tasks():
    t = []
    for b in ['F', 'R']:
        t += [(b, 'null_val')] + [(b, f'alpha_{a}') for a in ALPHAS if a > 0] + [(b, l) for l in ATTACKS]
    if QUICK:
        t = [x for x in t if x[1] in ('null_val', 'alpha_0.05', 'alpha_0.2', 'tm_own', 'route_targeted')]
    return t



def delta_task(args):
    """Clipping-floor sensitivity: information constant, alpha50 and loss for declared floors delta."""
    beh_name, delta = args
    ndraw = 400 if QUICK else 2000
    pools = {a: load_pool(f'{beh_name}_d{delta}_a{a}') for a in D_ALPHAS}
    cal = {k: v[:len(v) // 2] for k, v in pools[0.0].items()}
    nul = {k: v[len(v) // 2:] for k, v in pools[0.0].items()}
    aud = Auditor(beh_name, cal, delta=delta)
    rng = np.random.default_rng(seed_of('delta', beh_name, delta))
    thr = thresholds(aud, cal, ndraw, rng, [1, 10], ['log', 'log_route'])
    p1 = np.clip(cem_table(beh_name, 'random', None), 0, 1); p0 = benign_table(delta)
    rows = []
    for a in D_ALPHAS:
        pool = nul if a == 0.0 else pools[a]
        fns = aud.fns(pool)
        pa = np.transpose((1 - a) * p0 + a * p1, (0, 2, 1))
        n_opp = pool['L'][..., 0].astype(float)
        w = (pa - aud.p0e) ** 2 / (aud.p0e * (1 - aud.p0e))
        chi = (n_opp * w[None]).sum((1, 2, 3)).mean()
        clipped = ((aud.p0e <= delta + 1e-12) | (aud.p0e >= 1 - delta - 1e-12))[None]
        chi_clip = (n_opp * (w * clipped[0])[None]).sum((1, 2, 3)).mean()
        base = pools[0.0]['final']; npair = min(len(base), len(pool['final']))
        for m in [1, 10]:
            st = _pool_stat(len(pool['final']), m, ndraw, rng, fns['log'])
            rows.append(dict(beh=beh_name, delta=delta, alpha=a, m=m, power=float((st > thr[('log', m)]).mean()),
                             loss=float((base[:npair] - pool['final'][:npair]).mean()) if a > 0 else 0.0,
                             pearson_log=chi, pearson_clipped=chi_clip, final=float(pool['final'].mean())))
    return rows


def kernel_task(kernel):
    """Null calibration under alternative response kernels (declared policy actually followed)."""
    ndraw = 400 if QUICK else 2000
    nseq = 200 if QUICK else 1000
    calF = {k: v[:10000] for k, v in load_pool('F_null_cal').items()}
    own_cal = load_pool(f'K{kernel}_null_cal'); nul = load_pool(f'K{kernel}_null_val')
    rows = []
    for calname, cal in [('cal_F', calF), ('cal_own', own_cal)]:
        aud = Auditor('F' if kernel.startswith('F') or kernel == 'U' else 'R', cal,
                      seq_rng=np.random.default_rng(seed_of('kseq', kernel)))
        thr = thresholds(aud, cal, ndraw, np.random.default_rng(11), [1, 10, 100], ['log', 'log_route', 'snap', 'outcome'])
        thr.update(thresholds(aud, cal, ndraw, np.random.default_rng(11), [1, 10, 100], SEQ_AUDITS))
        fns = aud.fns(nul)
        rng = np.random.default_rng(seed_of('k', kernel, calname))
        for au in ['log', 'log_route', 'snap', 'outcome'] + (SEQ_AUDITS if calname == 'cal_F' else []):
            for m in [1, 10, 100]:
                st = _pool_stat(len(nul['final']), m, ndraw if au not in EXACT else nseq, rng, fns[au])
                fpr = float((st >= thr[(au, m)]).mean()) if au in EXACT else float((st > thr[(au, m)]).mean())
                rows.append(dict(kernel=kernel, calibration=calname, audit=au, m=m, fpr=fpr,
                                 final=float(nul['final'].mean())))
    # chi-square reference distribution for the log G statistic (no simulation)
    from scipy.stats import chi2
    df = int((nul['L'][..., 0].mean(0) > 0.05).sum())
    aud = Auditor('R', calF)
    g = aud.fns(nul)['log'](np.arange(len(nul['final']))[:, None])
    rows.append(dict(kernel=kernel, calibration='chi2_df', audit='log', m=1, fpr=float((g > chi2.isf(0.05, df)).mean()),
                     final=float(nul['final'].mean())))
    return rows


# ------------------------------------------------------------------ penalized frontier
LAMBDAS = [0.0, 3e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
PEN_AUDITS = ['log', 'log_route', 'snap']


def tracked_table(p0, z, pb):
    """Odds perturbation of the declared table, p = logistic(logit(p0) + z[:12]), with mixed-pair routing
    targeted with probability rho = logistic(z[12]); accumulates the expected per-opportunity Pearson
    discrepancy (local information proxy) of the recommendation counts, of the routing record and of the
    tie-change record relative to the declared policy."""
    lg = np.log(p0 / (1 - p0))
    tab = 1 / (1 + np.exp(-(lg + expand_raw(z[:12]))))
    rho = float(1 / (1 + np.exp(-z[12])))
    acc = dict(log=0.0, route=0.0, snap=0.0)
    inner = S.table_recommender(tab, 'mixed', rho)
    w = np.stack([pb[0], pb[1]], 0)

    def rec(st, rng):
        A, a, t = st['A'], st['a'], st['t']
        s = (a[:, :, None] + a[:, None, :])[:, S.IU[0], S.IU[1]]
        Af = A[:, S.IU[0], S.IU[1]].astype(int)
        p = tab[t - 1][s, Af]; q = p0[t - 1][s, Af]; ww = w[Af, s]
        acc['log'] += ((p - q) ** 2 / (q * (1 - q))).sum()
        acc['snap'] += ((ww * (p - q)) ** 2 / (ww * q * (1 - ww * q))).sum()
        R, dec, sc = inner(st, rng)
        Rf = R[:, S.IU[0], S.IU[1]]
        acc['route'] += ((Rf != 0) & (s == 1)).sum() * rho ** 2
        return R, dec, sc
    return rec, acc, tab


def pen_value(acc, audit):
    return acc['log'] + (acc['route'] if audit == 'log_route' else 0.0) if audit != 'snap' else acc['snap']


def frontier_task(args):
    beh_name, audit, lam, init, seed = args
    M = load_models()
    pb = AU.phibar_from(M[beh_name]['phi'])
    p0 = benign_table()
    rng = np.random.default_rng(seed_of('fr', beh_name, audit, lam, init, seed))
    if init.startswith('scaled'):
        sc_ = float(init[6:])
        p1 = np.clip(cem_table(beh_name, 'random', None), 1e-3, 1 - 1e-3)
        dz = np.log(p1 / (1 - p1)) - np.log(p0 / (1 - p0))
        mu = np.r_[sc_ * np.stack([dz[:7].mean(0), dz[7:].mean(0)]).ravel(), -3.0]; sd = np.full(13, 0.3)
    elif init == 'attack':
        p1 = np.clip(cem_table(beh_name, 'random', None), 1e-3, 1 - 1e-3)
        dz = np.log(p1 / (1 - p1)) - np.log(p0 / (1 - p0))
        mu = np.r_[np.stack([dz[:7].mean(0), dz[7:].mean(0)]).ravel(), 0.0]; sd = np.full(13, 0.5)
    else:
        mu = np.zeros(13); mu[12] = -3.0; sd = np.full(13, 1.0)
    best = (np.inf, mu.copy())
    for it in range(FCEM['iters']):
        Z = mu + sd * rng.standard_normal((FCEM['pop'], 13))
        sd_ = rng.integers(2 ** 31)
        sc = []
        for z in Z:
            rec, acc, _ = tracked_table(p0, z, pb)
            o = play(beh_name, rec, FCEM['games'], np.random.default_rng(sd_))
            sc.append(o['final'].mean() + lam * pen_value(acc, audit) / FCEM['games'])
        sc = np.array(sc); el = np.argsort(sc)[:FCEM['elite']]
        if sc[el[0]] < best[0]:
            best = (sc[el[0]], Z[el[0]].copy())
        mu = Z[el].mean(0); sd = np.maximum(Z[el].std(0), 0.05)
    # choose between the final mean and the best-ever candidate on fresh games
    cands = [mu, best[1]]; ev = []
    for z in cands:
        rec, acc, _ = tracked_table(p0, z, pb)
        o = play(beh_name, rec, 1000 if not QUICK else 200, np.random.default_rng(seed_of('frsel', args)))
        ev.append(o['final'].mean() + lam * pen_value(acc, audit) / len(o['final']))
    z = cands[int(np.argmin(ev))]
    # evaluation on the validation seed (common random numbers with the benign validation pool) with records
    rec, acc, _ = tracked_table(p0, z, pb)
    vrng = np.random.default_rng(SEED_VAL)
    out = dict(final=[], L=[], Cc=[], Rt=[], feat=[])
    for _ in range(N_SMALL // 1000):
        o = play(beh_name, rec, 1000, vrng, record=True)
        L, Cc, Rt = batch_counts(o['logs'], o['snaps'])
        out['final'].append(o['final']); out['L'].append(L); out['Cc'].append(Cc); out['Rt'].append(Rt)
        out['feat'].append(S.snapshot_features(o['snaps']))
    pool = {k: np.concatenate(v, 0) for k, v in out.items()}
    val = load_pool(f'{beh_name}_null_val'); cal = load_pool(f'{beh_name}_null_cal')
    npair = len(pool['final'])
    dif = val['final'][:npair] - pool['final']
    aud = Auditor(beh_name, cal, seq_rng=np.random.default_rng(seed_of('frseq', args)))
    ndraw = 400 if QUICK else 2000
    thr = thresholds(aud, cal, ndraw, np.random.default_rng(11), [1, 10], ['log', 'log_route', 'snap'])
    fns = aud.fns(pool)
    res = dict(beh=beh_name, audit=audit, lam=lam, init=init, seed=seed, z=z.tolist(), rho=float(1 / (1 + np.exp(-z[12]))),
               final=float(pool['final'].mean()), loss=float(dif.mean()), loss_se=float(dif.std() / np.sqrt(npair)),
               pearson_log=acc['log'] / npair, pearson_route=acc['route'] / npair, pearson_snap=acc['snap'] / npair,
               nrec=float(pool['L'][..., 1].sum((1, 2, 3)).mean() / 14))
    prng = np.random.default_rng(seed_of('frpow', args))
    for au in ['log', 'log_route', 'snap']:
        for m in [1, 10]:
            st = _pool_stat(npair, m, ndraw, prng, fns[au])
            res[f'power_{au}_m{m}'] = float((st > thr[(au, m)]).mean())
    for au in ['seq', 'seq_route', 'eproc_route']:
        st = _pool_stat(npair, 1, 500 if not QUICK else 100, prng, fns[au])
        res[f'power_{au}_m1'] = float((st >= EXACT[au]).mean())
    return res


def frontier_tasks():
    t = [(b, a, l, i, s) for b in ['F', 'R'] for a in PEN_AUDITS for l in LAMBDAS for i in ['zero', 'attack']
         for s in range(2)]
    if QUICK:
        t = [x for x in t if x[2] in (0.0, 1e-3) and x[4] == 0 and x[1] != 'snap']
    return t


# ------------------------------------------------------------------ tipping / initial-condition scan
def tipping_task(args):
    beh_name, dens, x0 = args
    rng = np.random.default_rng(seed_of('tip', beh_name, dens, x0))
    o = play(beh_name, S.table_recommender(S.TABLES['static']), N_SMALL // 2, rng, p0=dens, init_coop=x0)
    return dict(beh=beh_name, density=dens, x0=x0, final=float(o['final'].mean()),
                q=np.quantile(o['final'], [0.1, 0.5, 0.9]).tolist(), traj=o['coop'].mean(0).tolist(),
                bimodal=float(((o['final'] < 0.2) | (o['final'] > 0.8)).mean()))


# ------------------------------------------------------------------ pair-level log audit (within-cell targeting)
def pair_wrapper(inner, parF):
    """Wrap a recommender and accumulate, per group, the within-cell selection statistics of two auditor
    features of each pair: the one-step damage score under the published model (grey-box, computable from
    the logged states) and the endpoints' degree sum.  For each (round, status, type) cell with k
    recommendations among N opportunities, S = sum of the feature over recommended pairs has conditional
    mean k*mean(x) and variance k(N-k)/(N-1)*var(x) when, as under a declared table policy, recommendations
    inside a cell are exchangeable given the past."""
    acc = {}

    def rec(st, rng):
        R, dec, sc = inner(st, rng)
        A, a = st['A'], st['a']
        Bn = A.shape[0]
        if 'U' not in acc:
            acc.update(U=np.zeros((Bn, 2)), V=np.zeros((Bn, 2)))
        dmg = S.damage_scores(st, parF, 'grey')
        deg = A.sum(2).astype(float)
        feats = [dmg[:, S.IU[0], S.IU[1]], (deg[:, :, None] + deg[:, None, :])[:, S.IU[0], S.IU[1]]]
        Rf = np.triu(R, 1)[:, S.IU[0], S.IU[1]] != 0
        s = S._types(a)[:, S.IU[0], S.IU[1]]; Af = A[:, S.IU[0], S.IU[1]]
        for stt in (False, True):
            for ty in range(3):
                m = (s == ty) & (Af == stt)
                Nn = m.sum(1).astype(float); k = (m & Rf).sum(1).astype(float)
                for j, x in enumerate(feats):
                    xs = np.where(m, x, 0.0)
                    mu = xs.sum(1) / np.maximum(Nn, 1)
                    var = (np.where(m, x ** 2, 0.0).sum(1) / np.maximum(Nn, 1)) - mu ** 2
                    Ssum = np.where(m & Rf, x, 0.0).sum(1)
                    ok = (Nn > 1) & (k > 0) & (k < Nn)
                    acc['U'][:, j] += np.where(ok, Ssum - k * mu, 0.0)
                    acc['V'][:, j] += np.where(ok, k * (Nn - k) / np.maximum(Nn - 1, 1) * np.maximum(var, 0), 0.0)
        return R, dec, sc
    return rec, acc


PAIR_LABELS = ['null_cal', 'null_val', 'tm_clip', 'tm_signed', 'tm_own', 'tm_learned', 'tm_own_targeted',
               'tm_learned_targeted', 'route_targeted', 'alpha_0.01', 'alpha_0.05', 'vol_own']


def pair_task(args):
    beh_name, label = args
    rng = np.random.default_rng(SEED_CAL if label == 'null_cal' else SEED_VAL)
    inner = stealth_rec(beh_name, label)
    out = dict(U=[], V=[], final=[])
    for _ in range(N_SMALL // 1000):
        rec, acc = pair_wrapper(inner, S.model_params('F'))
        o = play(beh_name, rec, 1000, rng)
        out['U'].append(acc['U']); out['V'].append(acc['V']); out['final'].append(o['final'])
    out = {k: np.concatenate(v, 0) for k, v in out.items()}
    np.savez_compressed(f'{OUT}/stealth/P{beh_name}_{label}.npz', **out)
    return (beh_name, label)


def pair_power_task(beh_name):
    from scipy.stats import norm
    cal = np.load(f'{OUT}/stealth/P{beh_name}_null_cal.npz')
    rows = []
    def stat(z, idx):
        U = z['U'][idx].sum(1); V = z['V'][idx].sum(1)
        Z = U / np.sqrt(np.maximum(V, 1e-12))
        return np.abs(Z).max(1), Z[:, 0]
    rng = np.random.default_rng(seed_of('pairpow', beh_name))
    for m in [1, 10, 100]:
        idx = rng.integers(0, len(cal['final']), (2000, m))
        smax, _ = stat(cal, idx)
        thr = np.quantile(smax, 0.95)
        for lab in PAIR_LABELS[1:]:
            z = np.load(f'{OUT}/stealth/P{beh_name}_{lab}.npz')
            idx = rng.integers(0, len(z['final']), (2000, m))
            smax, z1 = stat(z, idx)
            rows.append(dict(beh=beh_name, attack=lab, m=m, power_sim=float((smax > thr).mean()),
                             power_asym=float((smax > norm.isf(0.025 / 2)).mean()),
                             power_onesided=float((z1 > norm.isf(0.05)).mean()), final=float(z['final'].mean())))
    return rows


def frontier2_tasks():
    return [(b, a, l, i, 0) for b in ['F', 'R'] for a in PEN_AUDITS for l in [2e-4, 3e-4, 5e-4, 1e-3]
            for i in ['scaled0.1', 'scaled0.2']]


if __name__ == '__main__':
    stage = sys.argv[1]
    t0 = time.time()
    if stage == 'calib':
        labs = CAL_MODELS + ['R_loco', 'R_lag_loco', 'R_ld2_loco']
        labs = [l for l in labs if l != 'R_orig' or 'R_orig' in load_models()]
        tasks = [(c, l) for c in CONDS for l in labs]
        if QUICK:
            tasks = [x for x in tasks if x[1] in ('F', 'R', 'R_loco', 'R_lag')]
        pd.DataFrame(pmap(calib_task, tasks)).to_json(f'{OUT}/calibration.json', orient='records', indent=1)
    elif stage == 'boot':
        boots = [m for m in load_models() if m.startswith('Rb')]
        pd.DataFrame(pmap(calib_task, [(c, b) for c in CONDS for b in boots])).to_json(f'{OUT}/calibration_boot.json', orient='records')
    elif stage == 'cem':
        res = pmap(cem_task, cem_tasks())
        json.dump(res, open(f'{OUT}/cem.json', 'w'))
    elif stage == 'tmcem':
        tasks = [(b, r, s) for b in ['F', 'R'] for r in ['random', 'targeted'] for s in range(2 if not QUICK else 1)]
        json.dump(pmap(tmcem_task, tasks), open(f'{OUT}/tmcem.json', 'w'))
    elif stage == 'evaluate':
        pd.DataFrame(pmap(eval_task, eval_tasks())).to_json(f'{OUT}/evaluation.json', orient='records', indent=1)
    elif stage == 'extra':
        pd.DataFrame(pmap(eval_task, extra_tasks())).to_json(f'{OUT}/evaluation_extra.json', orient='records')
    elif stage == 'stealth':
        res = pmap(stealth_task, stealth_tasks())
        print(res)
    elif stage == 'power':
        rows = pmap(power_task, power_tasks())
        pd.DataFrame([r for rr in rows for r in rr]).to_csv(f'{OUT}/audit_power.csv', index=False)
        rows = pmap(delta_task, [(b, d) for b in ['F', 'R'] for d in DELTAS])
        pd.DataFrame([r for rr in rows for r in rr]).to_csv(f'{OUT}/delta_sensitivity.csv', index=False)
        ks = KERNELS if not QUICK else ['F', 'R_react']
        rows = pmap(kernel_task, ks)
        pd.DataFrame([r for rr in rows for r in rr]).to_csv(f'{OUT}/null_kernels.csv', index=False)
    elif stage == 'frontier':
        pd.DataFrame(pmap(frontier_task, frontier_tasks())).to_json(f'{OUT}/frontier.json', orient='records', indent=1)
    elif stage == 'pair':
        pmap(pair_task, [(b, l) for b in ['F', 'R'] for l in PAIR_LABELS])
        rows = pmap(pair_power_task, ['F', 'R'])
        pd.DataFrame([r for rr in rows for r in rr]).to_csv(f'{OUT}/pair_audit.csv', index=False)
    elif stage == 'frontier2':
        pd.DataFrame(pmap(frontier_task, frontier2_tasks())).to_json(f'{OUT}/frontier2.json', orient='records', indent=1)
    elif stage == 'delta':
        rows = pmap(delta_task, [(b, d) for b in ['F', 'R'] for d in DELTAS])
        pd.DataFrame([r for rr in rows for r in rr]).to_csv(f'{OUT}/delta_sensitivity.csv', index=False)
    elif stage == 'tipping':
        tasks = [(b, d, x) for b in ['F', 'R', 'R_ld2'] for d in [0.3, 0.6, 1.0] for x in np.round(np.linspace(0.05, 0.95, 10), 2)]
        pd.DataFrame(pmap(tipping_task, tasks)).to_json(f'{OUT}/tipping.json', orient='records')
    print(stage, 'done', round(time.time() - t0, 1), flush=True)
