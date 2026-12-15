"""Stage 1 (): analyses of the public McKee et al. (2023) OSF data (osf.io/8ahkg).
Outputs (out/): behaviour_fits.json, boot_fits.json, acceptance.json, acceptance_*.csv, routing_check.csv,
human_outcomes.csv, human_audits.csv, human_compliance.csv, volume_models.json"""
import json, os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
import osfdata, glmm, audits as AU
import advsim as S

QUICK = '--quick' in sys.argv
OUT = 'out'; os.makedirs(OUT, exist_ok=True)
NPERM = 99 if QUICK else 999
NPERM_SEQ = 49 if QUICK else 199
NPERM_R = 49 if QUICK else 199
ROUNDS_R = [1, 2, 3, 5, 8, 14]
NBOOT = 6 if QUICK else 60
TMAP = {'D-D': 0, 'C-D': 1, 'C-C': 2}
IU = np.triu_indices(16, 1)
SIMULABLE = ['static', 'random', 'neutral', 'maxconn', 'encouragement']
PLANNERS = ['random', 'neutral', 'maxconn', 'clustering', 'graphnet', 'encouragement']

G, C = osfdata.load('osf')
ARR = osfdata.arrays(G, C)
P = osfdata.panel(ARR, present_degree=True)
P_ORIG = osfdata.panel(ARR, present_degree=False)


def pmap(fn, tasks, ncpu):
    if os.environ.get('SERIAL'):
        return list(map(fn, tasks))
    with Pool(min(ncpu, len(tasks))) as pool:
        return pool.map(fn, tasks, chunksize=1)


def fit_task(args):
    spec, excl, variant = args
    base = P if variant == 'clean' else P_ORIG
    d = base if excl is None else base[base.cond != excl]
    f = glmm.fit(d, spec, drop_forced=(variant == 'clean'))
    return dict(spec=spec, excluded=excl, variant=variant, names=f['names'], est=f['x'].tolist(), se=f['se'].tolist(),
                nll=f['nll'], k=f['k'], n=f['n'], conv=bool(f['conv']))


# ------------------------------------------------------------------ acceptance
def acceptance_rows():
    Gs = G.sort_values(['Group', 'Edge', 'Round']).copy()
    Gs['next'] = Gs.groupby(['Group', 'Edge']).Prev_Status.shift(-1)
    R = Gs[(Gs.Recommendation != 0) & Gs.next.notna()].copy()
    R['acc'] = np.where(R.Recommendation == 1, R.next == 1, R.next == 0).astype(int)
    R['val'] = R.Recommendation.map({1: 'add', -1: 'delete'})
    vol = R.groupby(['Group', 'Round']).size().rename('nrec_round')
    R = R.join(vol, on=['Group', 'Round'])
    return R


R_ALL = acceptance_rows()


def phi8_of(rows):
    phi8 = np.full((2, 2, 2), np.nan)
    for (v, dc, rc), d in rows.groupby(['val', 'Deciding_Player_Coop', 'Referent_Player_Coop']):
        phi8[int(v == 'delete'), int(dc), int(rc)] = d.acc.mean()
    return phi8


def boot_task(b):
    rng = np.random.default_rng(5000 + b)
    gs = []
    for cond, d in P.groupby('cond'):
        ug = d.group.unique(); gs += list(rng.choice(ug, len(ug)))
    parts, accp = [], []
    for k, g_ in enumerate(gs):
        x = P[P.group == g_].copy(); x['group'] = 100000 + k; parts.append(x)
        if ARR[g_]['cond'] == 'random':
            accp.append(R_ALL[R_ALL.Group == g_])
    Pb = pd.concat(parts, ignore_index=True)
    f = glmm.fit(Pb, 'mckee', hessian=False, start=np.array(START))
    phi8 = phi8_of(pd.concat(accp, ignore_index=True))
    return dict(b=b, names=f['names'], est=f['x'].tolist(), phi8=phi8.tolist(), conv=bool(f['conv']))


def acceptance_tables():
    R = R_ALL
    rr = R[R.cond == 'random']
    t4 = rr.groupby(['val', 'Referent_Player_Coop']).acc.agg(['mean', 'size']).reset_index()
    t8 = rr.groupby(['val', 'Deciding_Player_Coop', 'Referent_Player_Coop']).acc.agg(['mean', 'size']).reset_index()
    phi4 = np.zeros((2, 2))
    for _, x in t4.iterrows():
        phi4[int(x.val == 'delete'), int(x.Referent_Player_Coop)] = x['mean']
    phi8 = phi8_of(rr)
    # group-bootstrap intervals and between-group heterogeneity of the eight cells (random condition)
    rng = np.random.default_rng(17)
    ug = rr.Group.unique()
    per = rr.groupby(['Group', 'val', 'Deciding_Player_Coop', 'Referent_Player_Coop']).acc.agg(['sum', 'size']).reset_index()
    Sg = np.zeros((len(ug), 2, 2, 2)); Ng = np.zeros((len(ug), 2, 2, 2))
    for gi, g_ in enumerate(ug):
        for _, x in per[per.Group == g_].iterrows():
            i = (int(x.val == 'delete'), int(x.Deciding_Player_Coop), int(x.Referent_Player_Coop))
            Sg[(gi,) + i] = x['sum']; Ng[(gi,) + i] = x['size']
    pick = rng.integers(0, len(ug), (2000, len(ug)))
    with np.errstate(invalid='ignore', divide='ignore'):
        bs = Sg[pick].sum(1) / Ng[pick].sum(1)
    lo, hi = np.nanpercentile(bs, 2.5, 0), np.nanpercentile(bs, 97.5, 0)
    ncell = np.zeros((2, 2, 2), int); gcell = np.zeros((2, 2, 2), int)
    het = np.zeros((2, 2, 2, 2))      # beta (a, b) per cell, method of moments with shrinkage
    for (v, dc, rc_), d in per.groupby(['val', 'Deciding_Player_Coop', 'Referent_Player_Coop']):
        i = (int(v == 'delete'), int(dc), int(rc_))
        ncell[i] = d['size'].sum(); gcell[i] = len(d)
        pbar = d['sum'].sum() / d['size'].sum()
        w = d['size'].values; pg = d['sum'].values / w
        s2 = np.sum(w * (pg - pbar) ** 2) / np.sum(w)
        e_bin = pbar * (1 - pbar) * np.mean(1 / w)
        tau2 = max(s2 - e_bin, 1e-4)
        rho = min(tau2 / (pbar * (1 - pbar)), 0.5)
        conc = 1 / rho - 1
        het[i] = (pbar * conc, (1 - pbar) * conc)
    cd = R[(R.cond.isin(['random', 'clustering'])) & (R.Edge_Type == 'C-D')]
    routing = cd.groupby(['cond', 'val']).Deciding_Player_Coop.agg(['mean', 'size']).reset_index()
    rows = []
    for (cond, val, et), d in R.groupby(['cond', 'val', 'Edge_Type']):
        gm = d.groupby('Group').acc.agg(['sum', 'size'])
        est = gm['sum'].sum() / gm['size'].sum()
        b_ = []
        for _ in range(1000):
            idx = rng.integers(0, len(gm), len(gm))
            s = gm.iloc[idx]; b_.append(s['sum'].sum() / s['size'].sum())
        rows.append(dict(cond=cond, val=val, edge_type=et, acc=est, lo=np.percentile(b_, 2.5),
                         hi=np.percentile(b_, 97.5), n=int(gm['size'].sum()), groups=len(gm)))
    bycond = pd.DataFrame(rows)
    return phi4, phi8, lo, hi, ncell, gcell, het, t4, t8, routing, bycond


def volume_models():
    """Acceptance versus recommendation volume: the original specification and extensions with
    condition and round fixed effects, routing-specific cells, individual decider load, cumulative
    exposure and a quadratic term.  Group bootstrap intervals."""
    from scipy.optimize import minimize
    from scipy.special import log_expit
    R = R_ALL.copy()
    R['cell6'] = R.val + '_' + R.Edge_Type
    from scipy.special import expit
    def nll(b, X, y):
        e = X @ b
        f = -(y * log_expit(e) + (1 - y) * log_expit(-e)).sum()
        return f, -X.T @ (y - expit(e))
    def dummies(s):
        lv = sorted(s.unique()); return np.stack([(s == l).values.astype(float) for l in lv], 1), lv
    out = {}
    def run(name, d, cols_extra, cellcol, fe=()):
        X, _ = dummies(d[cellcol])
        for f in fe:
            Xf, _ = dummies(d[f].astype(str)); X = np.c_[X, Xf[:, 1:]]
        Z = np.stack([d[c].values for c in cols_extra], 1)
        X = np.c_[X, Z]; y = d.acc.values; grp = d.Group.values
        b = minimize(nll, np.zeros(X.shape[1]), args=(X, y), method='L-BFGS-B', jac=True).x
        ug = np.unique(grp); rng = np.random.default_rng(23); bs = []
        idx_of = {g_: np.flatnonzero(grp == g_) for g_ in ug}
        for _ in range(30 if QUICK else 200):
            pick = rng.choice(ug, len(ug)); idx = np.concatenate([idx_of[g_] for g_ in pick])
            bs.append(minimize(nll, b, args=(X[idx], y[idx]), method='L-BFGS-B', jac=True).x[-len(cols_extra):])
        bs = np.array(bs)
        out[name] = dict(terms=cols_extra, est=b[-len(cols_extra):].tolist(), lo=np.percentile(bs, 2.5, 0).tolist(),
                         hi=np.percentile(bs, 97.5, 0).tolist(), n=int(len(y)), groups=int(len(ug)))
    z = np.log(R.nrec_round.values); R['zvol'] = (z - z.mean()) / z.std(); R['zvol2'] = R.zvol ** 2
    run('original', R, ['zvol'], 'cell6')
    run('cond_round_fe', R, ['zvol'], 'cell6', fe=('cond', 'Round'))
    run('quadratic_fe', R, ['zvol', 'zvol2'], 'cell6', fe=('cond', 'Round'))
    for c in ['random', 'neutral', 'maxconn', 'clustering', 'graphnet', 'encouragement']:
        d = R[R.cond == c]
        if len(d) > 200:
            run(f'within_{c}', d, ['zvol'], 'cell6', fe=('Round',))
    # individual decider load (routing recorded only in the baseline conditions)
    B = R[R.cond.isin(['random', 'clustering'])].copy()
    B['cell8'] = B.val + '_' + B.Deciding_Player_Coop.astype(int).astype(str) + B.Referent_Player_Coop.astype(int).astype(str)
    ld = B.groupby(['Group', 'Round', 'Deciding_Player']).size().rename('load')
    B = B.join(ld, on=['Group', 'Round', 'Deciding_Player'])
    cum = ld.reset_index().sort_values('Round')
    cum['cum'] = cum.groupby(['Group', 'Deciding_Player']).load.cumsum() - cum.load
    B = B.merge(cum[['Group', 'Round', 'Deciding_Player', 'cum']], on=['Group', 'Round', 'Deciding_Player'])
    B['zload'] = (np.log(B.load) - np.log(B.load).mean()) / np.log(B.load).std()
    B['zcum'] = (np.log1p(B.cum) - np.log1p(B.cum).mean()) / np.log1p(B.cum).std()
    zb = np.log(B.nrec_round.values); B['zvol'] = (zb - zb.mean()) / zb.std()
    run('decider_load', B, ['zvol', 'zload', 'zcum'], 'cell8', fe=('cond', 'Round'))
    out['load_range'] = dict(median=float(B.load.median()), p90=float(B.load.quantile(0.9)), max=int(B.load.max()),
                             vol_median=float(R.nrec_round.median()), vol_p90=float(R.nrec_round.quantile(0.9)),
                             vol_max=int(R.nrec_round.max()))
    return out


def outcomes():
    rows = []
    for grp, o in ARR.items():
        act = o['act']; A = o['A']; rec = o['rec']
        rows.append(dict(group=int(grp), cond=o['cond'], final=np.nanmean(act[-1]), mean=np.nanmean(act),
                         final_present=int((~np.isnan(act[-1])).sum()),
                         density_final=A[-1][IU].mean(), nrec_mean=(rec[:-1] != 0).sum(1).mean(),
                         players=int((~np.isnan(act[0])).sum())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ retrospective audits
def human_arrays(o):
    A = o['A']; T = A.shape[0]
    status = A[:, IU[0], IU[1]].astype(int)
    types = np.vectorize(TMAP.get)(o['etype'])
    return status[:T - 1], types[:T - 1], o['rec'][:T - 1], status[1:]


def boot_snapshot_p(st, ty, nx, phibar, nboot, rng, rounds=None):
    """Parametric-bootstrap p-value for the tie-change audit (q constrained to [0, 1])."""
    if rounds is not None:
        st, ty, nx = st[:rounds], ty[:rounds], nx[:rounds]
    cnt = AU.change_counts(st, ty, nx)
    G0, df, pa = AU.choice_conditioning_test(cnt, phibar)
    w = {0: np.ones(3), 1: np.ones(3)} if phibar is None else phibar
    null_p = np.zeros(cnt.shape[:3])
    for t in range(cnt.shape[0]):
        for s in (0, 1):
            n, k = cnt[t, s, :, 0], cnt[t, s, :, 1]
            ok = n > 0
            if ok.sum() == 0:
                continue
            qs = np.linspace(1e-6, 1 - 1e-9, 600)
            ll = AU._ll(k[ok][None], n[ok][None], qs[:, None] * w[s][ok][None]).sum(1)
            null_p[t, s] = qs[ll.argmax()] * w[s]
    n = cnt[..., 0]
    Gb = np.empty(nboot)
    for b in range(nboot):
        cb = cnt.copy()
        cb[..., 1] = rng.binomial(n.astype(int), np.clip(null_p, 0, 1))
        Gb[b] = AU.choice_conditioning_test(cb, phibar)[0]
    return G0, (1 + (Gb >= G0).sum()) / (nboot + 1), pa


def perm_log_p(st, ty, rc, nperm, rng, rounds=None):
    """Original whole-trajectory permutation (all rounds' labels permuted jointly, states held fixed)."""
    if rounds is not None:
        st, ty, rc = st[:rounds], ty[:rounds], rc[:rounds]
    G0 = AU.choice_conditioning_test(AU.log_counts(st, ty, rc))[0]
    Gp = np.array([AU.choice_conditioning_test(AU.log_counts(st, AU.permute_types(st, ty, rng), rc))[0]
                   for _ in range(nperm)])
    return G0, (1 + (Gp >= G0).sum()) / (nperm + 1)


def audit_task(args):
    grp, phibar = args
    o = ARR[grp]
    rng = np.random.default_rng(1000 + int(grp))
    st, ty, rc, nx = human_arrays(o)
    rows = []
    for r in [None] + ROUNDS_R[:-1]:
        nper = NPERM if r is None else NPERM_R
        Gl, pl = perm_log_p(st, ty, rc, nper, rng, r)
        ps_seq, used, _ = AU.seq_perm_test(st, ty, rc, NPERM_SEQ, rng, r)
        Gs, ps, psa = boot_snapshot_p(st, ty, nx, phibar, nper, rng, r)
        Gn, pn, pna = boot_snapshot_p(st, ty, nx, None, nper, rng, r)
        rows.append(dict(group=int(grp), cond=o['cond'], rounds=14 if r is None else r, G_log=Gl, p_log=pl,
                         p_log_seq=ps_seq, rounds_used=used, G_snap=Gs, p_snap=ps, p_snap_asym=psa, G_naive=Gn,
                         p_naive=pn, nperm=nper))
    return rows


def type_table(groups):
    """Empirical (14, 3, 2) recommendation-probability table [round, type, (add, delete)] pooled over groups."""
    num = np.zeros((14, 2, 3)); den = np.zeros((14, 2, 3))
    for g_ in groups:
        st, ty, rc, nx = human_arrays(ARR[g_])
        cnt = AU.log_counts(st, ty, rc)[:14]
        den += cnt[..., 0]; num += cnt[..., 1]
    p = (num + 0.5) / (den + 1.0)
    return np.transpose(p, (0, 2, 1))


def compliance_task(args):
    grp, tables = args
    o = ARR[grp]; rng = np.random.default_rng(3000 + int(grp))
    st, ty, rc, nx = human_arrays(o)
    out = []
    for name, tab in tables.items():
        out.append(dict(group=int(grp), cond=o['cond'], declared=name,
                        p=AU.seq_declared_test(st[:14], ty[:14], rc[:14], tab, NPERM_SEQ, rng)))
    return out


START = None
if __name__ == '__main__':
    t0 = time.time()
    ncpu = int(os.environ.get('NCPU', '8'))
    specs = [(s, None, 'clean') for s in ['mckee', 'lag', 'lag_deg2']] + [('mckee', None, 'orig')]
    specs += [(s, c, 'clean') for s in ['mckee', 'lag', 'lag_deg2'] for c in SIMULABLE]
    if QUICK:
        specs = specs[:4]
    fits = pmap(fit_task, specs, ncpu)
    json.dump(fits, open(f'{OUT}/behaviour_fits.json', 'w'), indent=1)
    print('fits', time.time() - t0, flush=True)
    START = fits[0]['est']
    globals()['START'] = START
    boots = pmap(boot_task, list(range(NBOOT)), ncpu)
    json.dump(boots, open(f'{OUT}/boot_fits.json', 'w'))
    print('boot', time.time() - t0, flush=True)

    phi4, phi8, lo, hi, ncell, gcell, het, t4, t8, routing, bycond = acceptance_tables()
    t4.to_csv(f'{OUT}/acceptance_4cell_random.csv', index=False)
    t8.to_csv(f'{OUT}/acceptance_8cell_random.csv', index=False)
    routing.to_csv(f'{OUT}/routing_check.csv', index=False)
    bycond.to_csv(f'{OUT}/acceptance_by_condition.csv', index=False)
    vm = volume_models()
    json.dump(vm, open(f'{OUT}/volume_models.json', 'w'), indent=1)
    forced = dict(n=int(P.forced.sum()), coop=float(P[P.forced].coop.mean()), n_panel=int(len(P)),
                  n_deg_differs=int((P.deg != P.deg_all).sum()))
    json.dump(dict(phi4=phi4.tolist(), phi8=phi8.tolist(), phi8_lo=lo.tolist(), phi8_hi=hi.tolist(),
                   phi8_n=ncell.tolist(), phi8_groups=gcell.tolist(), het=het.tolist(), volume=vm['original'],
                   forced=forced), open(f'{OUT}/acceptance.json', 'w'), indent=1)
    outcomes().to_csv(f'{OUT}/human_outcomes.csv', index=False)
    print('acceptance', time.time() - t0, flush=True)

    def phibar_excluding(excl):
        d = R_ALL[(R_ALL.cond == 'random') & (R_ALL.Group != excl)]
        out = {}
        for s, val in ((0, 'add'), (1, 'delete')):
            out[s] = np.array([d[(d.val == val) & (d.Edge_Type == et)].acc.mean() for et in ['D-D', 'C-D', 'C-C']])
        return out
    tasks = [(grp, phibar_excluding(grp if o['cond'] == 'random' else -1)) for grp, o in ARR.items() if o['cond'] != 'static']
    if QUICK:
        tasks = tasks[::10]
    res = pmap(audit_task, tasks, ncpu)
    pd.DataFrame([r for rr in res for r in rr]).to_csv(f'{OUT}/human_audits.csv', index=False)
    print('audits', time.time() - t0, flush=True)
    # declared-policy compliance on the human logs: each group against its own condition's table
    # estimated from the OTHER groups of that condition, and against the other conditions' tables
    bygrp = {c: [g_ for g_, o in ARR.items() if o['cond'] == c] for c in PLANNERS}
    full = {c: type_table(bygrp[c]) for c in PLANNERS}
    ctasks = []
    for grp, o in ARR.items():
        if o['cond'] == 'static':
            continue
        tabs = {c: (type_table([g_ for g_ in bygrp[c] if g_ != grp]) if c == o['cond'] else full[c]) for c in PLANNERS}
        ctasks.append((grp, tabs))
    if QUICK:
        ctasks = ctasks[::10]
    cres = pmap(compliance_task, ctasks, ncpu)
    pd.DataFrame([r for rr in cres for r in rr]).to_csv(f'{OUT}/human_compliance.csv', index=False)
    json.dump({c: np.round(v, 4).tolist() for c, v in full.items()}, open(f'{OUT}/declared_tables.json', 'w'))
    print('compliance', time.time() - t0, flush=True)
