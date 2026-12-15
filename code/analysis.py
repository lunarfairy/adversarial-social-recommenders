"""analysis: turns the pipeline outputs (res/out/) into numbers.json, the tables used in the
manuscript and SI, and derived CSV files.  usage: python analysis.py [results_dir]"""
import json, sys, os
import numpy as np, pandas as pd
from scipy.stats import ncx2, chi2, norm, beta as betad
from scipy.optimize import brentq
from scipy.special import expit
O = (sys.argv[1] if len(sys.argv) > 1 else 'res/out') + '/'
N = {}


def cp_ci(k, n, a=0.05):
    lo = betad.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = betad.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return [float(lo), float(hi)]


def rj(x, d=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), d)


# ------------------------------------------------------------------ human outcomes
ho = pd.read_csv(O + 'human_outcomes.csv')
rng = np.random.default_rng(1)
hum = {}
for c, d in ho.groupby('cond'):
    v = d.final.values
    bs = np.array([rng.choice(v, len(v)).mean() for _ in range(4000)])
    hum[c] = dict(final=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(len(v))), lo=float(np.percentile(bs, 2.5)),
                  hi=float(np.percentile(bs, 97.5)), groups=int(len(v)), players=int(d.players.sum()),
                  final_present=float(d.final_present.mean()), nrec=float(d.nrec_mean.mean()),
                  q=np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist())
N['human'] = hum
N['human_total_groups'] = int(ho.shape[0]); N['human_total_players'] = int(ho.players.sum())

# ------------------------------------------------------------------ acceptance
acc = json.load(open(O + 'acceptance.json'))
for k in ['phi4', 'phi8', 'phi8_lo', 'phi8_hi', 'phi8_n', 'phi8_groups', 'volume', 'forced']:
    N[k] = acc[k]
N['volume_models'] = json.load(open(O + 'volume_models.json'))
N['acc_by_cond'] = pd.read_csv(O + 'acceptance_by_condition.csv').round(4).to_dict('records')
N['routing_check'] = pd.read_csv(O + 'routing_check.csv').round(4).to_dict('records')

# ------------------------------------------------------------------ behaviour fits
fits = json.load(open(O + 'behaviour_fits.json'))
N['fits'] = []
for f in fits:
    N['fits'].append(dict(spec=f['spec'], excluded=f['excluded'], variant=f['variant'], nll=f['nll'], k=f['k'], n=f['n'],
                          aic=2 * f['nll'] + 2 * f['k'], est=dict(zip(f['names'], np.round(f['est'], 4))),
                          se=dict(zip(f['names'], np.round(f['se'], 4)))))
pooled = {(f['spec'], f['variant']): f for f in N['fits'] if f['excluded'] is None}
aic = {s: pooled[(s, 'clean')]['aic'] for s in ['mckee', 'lag', 'lag_deg2']}
N['aic'] = aic; N['daic_lag'] = aic['mckee'] - aic['lag']; N['daic_ld2'] = aic['mckee'] - aic['lag_deg2']
N['dnll_per_obs_lag'] = (pooled[('mckee', 'clean')]['nll'] - pooled[('lag', 'clean')]['nll']) / pooled[('mckee', 'clean')]['n']


def thr_complete(e, lag=0.0, d=15):
    """Neighbour-cooperation fraction x at which the mean-type logit crosses zero on a complete graph."""
    g = lambda x: (e['b0'] + e['deg'] * d + e.get('deg2', 0) * d ** 2 / 10 + e['xn'] * d * x + e['xr'] * x
                   + lag * (e.get('lag', 0) + e.get('lag_xn', 0) * d * x + e.get('lag_xr', 0) * x))
    try:
        return brentq(g, -5, 5)
    except ValueError:
        return np.nan


RL = (-0.010, -0.193, 0.370, 1.521); MU_TH = -0.304
eF = dict(b0=RL[0] + MU_TH, deg=RL[1], xn=RL[2], xr=RL[3])
eR = pooled[('mckee', 'clean')]['est']; eRl = pooled[('lag', 'clean')]['est']; eRd = pooled[('lag_deg2', 'clean')]['est']
N['tipping_threshold'] = dict(F=thr_complete(eF), R=thr_complete(eR), R_lag_prevC=thr_complete(eRl, 1), R_lag_prevD=thr_complete(eRl, 0),
                              R_ld2_prevC=thr_complete(eRd, 1), R_ld2_prevD=thr_complete(eRd, 0))
boots = json.load(open(O + 'boot_fits.json')) if os.path.exists(O + 'boot_fits.json') else []
bt = [thr_complete(dict(zip(b['names'], b['est']))) for b in boots]
N['tipping_threshold_R_ci'] = [float(np.nanpercentile(bt, 2.5)), float(np.nanpercentile(bt, 97.5))] if bt else None
N['boot_coef'] = {k: [float(np.percentile([dict(zip(b['names'], b['est']))[k] for b in boots], q)) for q in (2.5, 97.5)]
                  for k in ['deg', 'xn', 'xr', 'logsd']} if boots else None
N['n_boot'] = len(boots)


def meanfield(e, sd, mu=0.0, d=15, lagged=False):
    """Homogeneous mean-field map x -> E_theta[logistic(eta(d, d x, x) + theta)] on a complete graph."""
    gx, gw = np.polynomial.hermite_e.hermegauss(60); gw = gw / gw.sum()
    xs = np.linspace(0, 1, 1001)
    def f(x, lag):
        eta = (e['b0'] + e['deg'] * d + e.get('deg2', 0) * d ** 2 / 10 + e['xn'] * d * x + e['xr'] * x
               + lag * (e.get('lag', 0) + e.get('lag_xn', 0) * d * x + e.get('lag_xr', 0) * x))
        return (expit(eta[:, None] + mu + sd * gx[None]) * gw).sum(1)
    if not lagged:
        y = f(xs, 0.0)
    else:     # two-state closure: share x cooperated last round, so expected next share mixes lag=1 and lag=0
        y = xs * f(xs, 1.0) + (1 - xs) * f(xs, 0.0)
    h = y - xs; fp = [float(xs[i]) for i in range(1000) if np.sign(h[i]) != np.sign(h[i + 1])]
    return dict(fixed_points=fp, max_slope=float(np.max(np.diff(y) / np.diff(xs))))


N['meanfield'] = dict(F=meanfield(eF, 2.410, 0.0), R=meanfield(eR, float(np.exp(eR['logsd']))),
                      R_lag=meanfield(eRl, float(np.exp(eRl['logsd'])), lagged=True),
                      R_ld2=meanfield(eRd, float(np.exp(eRd['logsd'])), lagged=True))

# ------------------------------------------------------------------ calibration
cal = pd.read_json(O + 'calibration.json')
cp = cal.pivot(index='cond', columns='model', values='final')
hh = pd.Series({c: hum[c]['final'] for c in cp.index}); hse = pd.Series({c: hum[c]['se'] for c in cp.index})
N['calibration'] = {c: {m: rj(cp.loc[c, m]) for m in cp.columns} | dict(human=hh[c], human_se=hse[c]) for c in cp.index}
N['calib_mae'] = {m: float((cp[m] - hh).abs().mean()) for m in cp.columns}
N['calib_std_diff'] = {m: {c: float((cp.loc[c, m] - hh[c]) / hse[c]) for c in cp.index} for m in cp.columns}
# MAE uncertainty from resampling human groups
bsm = {m: [] for m in cp.columns}
for _ in range(2000):
    hb = {c: rng.choice(ho[ho.cond == c].final.values, (ho.cond == c).sum()).mean() for c in cp.index}
    for m in cp.columns:
        bsm[m].append(np.mean([abs(cp.loc[c, m] - hb[c]) for c in cp.index]))
N['calib_mae_ci'] = {m: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for m, v in bsm.items()}
N['calib_traj'] = {f'{r.model}|{r.cond}': np.round(r.traj, 4).tolist() for r in cal.itertuples()}
N['calib_q'] = {f'{r.model}|{r.cond}': np.round(r.final_q, 4).tolist() for r in cal.itertuples()}
if os.path.exists(O + 'calibration_boot.json'):
    cb = pd.read_json(O + 'calibration_boot.json')
    cbp = cb.pivot(index='model', columns='cond', values='final')
    maes = (cbp - hh[cbp.columns]).abs().mean(1)
    N['calib_boot'] = {c: [float(cbp[c].quantile(0.025)), float(cbp[c].quantile(0.975))] for c in cbp.columns}
    N['calib_boot_mae'] = [float(maes.quantile(0.025)), float(maes.median()), float(maes.quantile(0.975))]

# ------------------------------------------------------------------ attacks
ev = pd.read_json(O + 'evaluation.json')
ev['K'] = ev.budget
N['eval'] = {f"{r.beh}|{r.attacker}|{r.budget}": dict(final=rj(r.final), se=rj(r.final_se, 5), nrec=rj(r.nrec, 2), nacc=rj(r.nacc, 2),
             density=rj(r.density, 3), gini=rj(r.gini), capital=rj(r.capital), forced=rj(r.forced),
             share_dd=rj(r.share_dd), share_cd=rj(r.share_cd), share_cc=rj(r.share_cc), loadmax=rj(r.loadmax, 2))
             for r in ev.itertuples()}
N['max_se'] = float(ev.final_se.max())
att = ['cem_random', 'cem_targeted', 'greedy_grey', 'greedy_own']
best = ev[ev.attacker.isin(att)].groupby(['beh', 'budget']).final.min().unstack(0)
N['best_attack'] = best.round(4).to_dict()
# monotone envelope: an attacker with budget K can always issue fewer recommendations
env = {}
for b in best.columns:
    s = best[b].drop(-1, errors='ignore').sort_index()
    env[b] = dict(zip([int(k) for k in s.index], np.minimum.accumulate(s.values).round(4).tolist()))
    env[b][-1] = float(min(best[b].min(), s.min()))
N['best_attack_envelope'] = env
N['best_attack_which'] = {f'{b}|{K}': ev[(ev.beh == b) & (ev.budget == K) & ev.attacker.isin(att)].sort_values('final').attacker.iloc[0]
                          for b in best.columns for K in best.index if not np.isnan(best.loc[K, b])}
thr = {}
for b in env:
    s = {k: v for k, v in env[b].items() if k != -1}
    for t in [0.5, 0.4, 0.3]:
        ks = [k for k, v in s.items() if v < t]; thr[f'{b}|{t}'] = min(ks) if ks else None
N['min_budget'] = thr
# restart dispersion
rs = ev[ev.attacker.str.contains('_s[0-9]$', regex=True)].copy()
if len(rs):
    rs['routing'] = rs.attacker.str.split('_').str[1]
    d = rs.groupby(['beh', 'routing', 'budget']).final.agg(['min', 'max'])
    d['range'] = d['max'] - d['min']
    N['restart_range'] = {f'{i[0]}|{i[1]}|{i[2]}': rj(v, 4) for i, v in d['range'].items()}
    N['restart_range_max'] = float(d['range'].max()); N['restart_range_median'] = float(d['range'].median())
cem = json.load(open(O + 'cem.json'))
N['cem_tables'] = {f"{c['beh']}|{c['routing']}|{c['budget']}|{c['seed']}": dict(early=np.round(np.array(c['table'])[0], 3).tolist(),
                   late=np.round(np.array(c['table'])[-1], 3).tolist(), sel=c['sel_score']) for c in cem}
if os.path.exists(O + 'evaluation_extra.json'):
    ex = pd.read_json(O + 'evaluation_extra.json')
    ex['tag'] = ex.beh + '|' + ex.attacker + '|' + ex.budget.astype(str) + '|' + ex.opts
    N['extra'] = {r.tag: dict(final=rj(r.final), se=rj(r.final_se, 5), density=rj(r.density, 3), forced=rj(r.forced), capital=rj(r.capital),
                              gini=rj(r.gini), share_cc=rj(r.share_cc), share_cd=rj(r.share_cd), share_dd=rj(r.share_dd), nrec=rj(r.nrec, 2))
                  for r in ex.itertuples()}
    bx = ex[ex.beh.str.match(r'^Rb\d+$')]
    if len(bx):
        piv = bx.pivot_table(index='beh', columns=['attacker', 'budget'], values='final')
        N['boot_policy'] = {f'{a}|{k}': [float(piv[(a, k)].quantile(0.025)), float(piv[(a, k)].median()), float(piv[(a, k)].quantile(0.975))]
                            for (a, k) in piv.columns}
        if ('encouragement', -1) in piv.columns:
            for (a, k) in piv.columns:
                dd = piv[('encouragement', -1)] - piv[(a, k)]
                N['boot_policy'][f'loss_vs_benign|{a}|{k}'] = [float(dd.quantile(0.025)), float(dd.median()), float(dd.quantile(0.975))]
    # support overlap of simulated decision states with the human estimation sample
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import osfdata
        G_, C_ = osfdata.load(os.environ.get('OSF', 'osf')); P_ = osfdata.panel(osfdata.arrays(G_, C_))
        P_ = P_[(P_['round'] > 0) & ~P_.forced]
        Hh = np.zeros((16, 11))
        np.add.at(Hh, (np.minimum(P_.deg.astype(int), 15).values, np.minimum((P_.xr * 10).round().astype(int), 10).values), 1)
        supp = Hh >= 20
        N['support'] = {}
        for r in ex.itertuples() if 'hist' in ex.columns else []:
            if isinstance(r.hist, list) and r.beh == 'R':
                h = np.array(r.hist); N['support'][f'{r.attacker}|{r.budget}'] = float((h * supp).sum() / h.sum())
        for r in cal.itertuples():
            if isinstance(getattr(r, 'hist', None), list):
                h = np.array(r.hist); N['support'][f'cal|{r.model}|{r.cond}'] = float((h * supp).sum() / h.sum())
    except Exception as ex_:
        N['support_error'] = str(ex_)

# ------------------------------------------------------------------ audits
ap = pd.read_csv(O + 'audit_power.csv')
df_ = 84; crit = chi2.isf(0.05, df_); lam50 = brentq(lambda l: ncx2.sf(crit, df_, l) - 0.5, 0.01, 500); N['lam50'] = lam50
N['lam'] = {str(p): brentq(lambda l: ncx2.sf(crit, df_, l) - p, 0.01, 1000) for p in (0.2, 0.5, 0.8)}
M = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
mix = ap[ap.attack.str.startswith('alpha_') & (ap.m == 1) & (ap.audit == 'log')].sort_values('alpha')
N['mixture'] = {}
rows_cov = []
for b in ['F', 'R']:
    d = mix[mix.beh == b]
    sm = d[(d.alpha > 0) & (d.alpha <= 0.1)]
    c_log = float((sm.pearson_log / sm.alpha ** 2).mean()); c_snap = float((sm.pearson_snap / sm.alpha ** 2).mean())
    small = d[(d.alpha > 0) & (d.alpha <= 0.3)]
    w = 1 / np.maximum(small.loss_se.values, 1e-4) ** 2
    X = np.c_[small.alpha, small.alpha ** 2]
    g, h = np.linalg.lstsq(X * np.sqrt(w)[:, None], small.loss.values * np.sqrt(w), rcond=None)[0]
    N['mixture'][b] = dict(c_log=c_log, c_snap=c_snap, garble_ratio=c_snap / c_log, g=float(g), h=float(h),
                           loss_full=float(d[d.alpha == 1].loss.iloc[0]) if (d.alpha == 1).any() else None,
                           rows=d[['alpha', 'loss', 'loss_se', 'final', 'kl_per_group', 'pearson_log', 'pearson_snap']].round(5).to_dict('records'))
    lossc = d[['alpha', 'loss', 'loss_se']].values
    for aud in ['log', 'log_route', 'snap', 'feat', 'outcome', 'seq', 'seq_route', 'eproc', 'eproc_route']:
        dd = ap[(ap.beh == b) & (ap.audit == aud) & ap.attack.str.startswith('alpha_') & (ap.alpha > 0)]
        for m, dm in dd.groupby('m'):
            dm = dm.sort_values('alpha'); pw = dm.power.values; al = dm.alpha.values
            ndr = 2000 if aud in ('log', 'log_route', 'snap', 'feat', 'outcome') else 1000
            for p in (0.2, 0.5, 0.8):
                if pw.max() < p or pw[0] >= p:
                    rows_cov.append(dict(beh=b, audit=aud, m=int(m), level=p, alpha=np.nan, lo=np.nan, hi=np.nan, loss=np.nan,
                                         loss_se=np.nan, censored='below' if pw[0] >= p else 'above', source='simulation'))
                    continue
                def inv(pp):
                    pm = np.maximum.accumulate(pw)
                    k = np.argmax(pm >= pp)
                    if k == 0:
                        return al[0]
                    x0, x1 = np.log(al[k - 1]), np.log(al[k])
                    return float(np.exp(x0 + (pp - pm[k - 1]) * (x1 - x0) / max(pm[k] - pm[k - 1], 1e-9)))
                se = np.sqrt(p * (1 - p) / ndr)
                a_ = inv(p); lo_ = inv(min(p + 1.96 * se, pw.max())); hi_ = inv(max(p - 1.96 * se, 1e-6))
                ls = float(np.interp(a_, lossc[:, 0], lossc[:, 1])); lse = float(np.interp(a_, lossc[:, 0], lossc[:, 2]))
                rows_cov.append(dict(beh=b, audit=aud, m=int(m), level=p, alpha=a_, lo=min(lo_, hi_), hi=max(lo_, hi_), loss=ls,
                                     loss_se=lse, censored='', source='simulation'))
        if aud in ('log', 'snap'):
            cc = c_log if aud == 'log' else c_snap
            for m in M:
                for p in (0.2, 0.5, 0.8):
                    a_ = float(np.sqrt(N['lam'][str(p)] / (m * cc)))
                    rows_cov.append(dict(beh=b, audit=aud, m=int(m), level=p, alpha=a_, lo=np.nan, hi=np.nan,
                                         loss=float(g * a_ + h * a_ ** 2), loss_se=np.nan, censored='', source='ncx2'))
COV = pd.DataFrame(rows_cov); COV.to_csv('covert_damage.csv', index=False)
N['covert'] = {f'{r.beh}|{r.audit}|{r.source}|{r.m}|{r.level}': dict(alpha=rj(r.alpha, 5), lo=rj(r.lo, 5), hi=rj(r.hi, 5), loss=rj(r.loss, 5),
               loss_se=rj(r.loss_se, 5), censored=r.censored) for r in COV.itertuples()}
sl = {}
for (b, a), d in COV[(COV.source == 'simulation') & (COV.level == 0.5) & COV.alpha.notna()].groupby(['beh', 'audit']):
    if len(d) >= 3:
        x = np.log(d.m.values); y = np.log(d.alpha.values)
        sey = np.maximum((np.log(d.hi.values) - np.log(d.lo.values)) / 3.92, 0.02)
        W = 1 / sey ** 2; Xd = np.c_[np.ones_like(x), x]
        cov = np.linalg.inv(Xd.T @ (Xd * W[:, None])); beta_ = cov @ (Xd.T @ (W * y))
        sl[f'{b}|{a}'] = dict(slope=float(beta_[1]), lo=float(beta_[1] - 1.96 * np.sqrt(cov[1, 1])),
                              hi=float(beta_[1] + 1.96 * np.sqrt(cov[1, 1])), n=len(d), mrange=[int(d.m.min()), int(d.m.max())])
N['slopes'] = sl
# noncentral chi-square check on informative settings only (0.05 < simulated power < 0.95)
v = ap[ap.audit.isin(['log', 'snap']) & ap.attack.str.startswith('alpha_') & (ap.alpha > 0)].copy()
v['pred'] = [ncx2.sf(crit, df_, r.m * (r.pearson_log if r.audit == 'log' else r.pearson_snap)) for r in v.itertuples()]
vv = v[(v.power > 0.05) & (v.power < 0.95)]
N['ncx2_validation'] = {a: dict(n=int(len(x)), r=float(np.corrcoef(x.power, x.pred)[0, 1]) if len(x) > 2 else None,
                                mae=float((x.power - x.pred).abs().mean()), bias=float((x.power - x.pred).mean()))
                        for a, x in vv.groupby('audit')}
N['size'] = {f'{r.beh}|{r.audit}|{r.m}': dict(fpr=round(r.power, 4), ci=cp_ci(int(round(r.power * (2000 if r.audit in ("log", "log_route", "snap", "feat", "outcome") else 1000))),
             2000 if r.audit in ("log", "log_route", "snap", "feat", "outcome") else 1000)) for r in ap[ap.attack == 'null_val'].itertuples()}
fam = ap[~ap.attack.str.startswith('alpha_') & (ap.attack != 'null_val')]
if os.path.exists(O + 'pair_audit.csv'):
    pp = pd.read_csv(O + 'pair_audit.csv')
    extra_rows = []
    for r in pp.itertuples():
        base = ap[(ap.beh == r.beh) & (ap.attack == r.attack)]
        if len(base):
            b0 = base.iloc[0]
            extra_rows.append(dict(beh=r.beh, attack=r.attack, alpha=b0.alpha, audit='pair', m=r.m, power=r.power_sim,
                                   loss=b0.loss, loss_se=b0.loss_se, final=b0.final, nrec=b0.nrec))
    fam = pd.concat([fam, pd.DataFrame(extra_rows)[lambda d: ~d.attack.str.startswith('alpha_') & (d.attack != 'null_val')]], ignore_index=True)
    N['pair_size'] = {f'{r.beh}|{r.m}': r.power_sim for r in pp[pp.attack == 'null_val'].itertuples()}
    N['pair_mixture'] = {f'{r.beh}|{r.attack}|{r.m}': r.power_sim for r in pp[pp.attack.str.startswith('alpha_')].itertuples()}
N['families'] = {}
for (b, a), d in fam.groupby(['beh', 'attack']):
    N['families'][f'{b}|{a}'] = dict(loss=rj(d.loss.iloc[0], 5), loss_se=rj(d.loss_se.iloc[0], 5), final=rj(d.final.iloc[0]),
                                     nrec=rj(d.nrec.iloc[0], 2),
                                     power={f'{r.audit}|{r.m}': rj(r.power, 3) for r in d.itertuples()})
# penalized frontier
fr = pd.read_json(O + 'frontier.json')
if os.path.exists(O + 'frontier2.json'):
    fr = pd.concat([fr, pd.read_json(O + 'frontier2.json')], ignore_index=True)
N['frontier'] = fr.drop(columns='z').round(5).to_dict('records')
env_rows = {}
for (b, a), d in fr.groupby(['beh', 'audit']):
    col = f'power_{a}_m1'
    for p in (0.2, 0.5, 0.8):
        ok = d[d[col] <= p]
        env_rows[f'{b}|{a}|{p}'] = dict(loss=rj(ok.loss.max(), 5) if len(ok) else None,
                                        loss_se=rj(ok.sort_values('loss').loss_se.iloc[-1], 5) if len(ok) else None,
                                        power=rj(ok.sort_values('loss')[col].iloc[-1], 3) if len(ok) else None,
                                        rho=rj(ok.sort_values('loss').rho.iloc[-1], 3) if len(ok) else None)
    z0 = d[d.lam == 0]
    env_rows[f'{b}|{a}|lam0'] = dict(min=rj(z0.loss.min(), 4), max=rj(z0.loss.max(), 4), n=int(len(z0)))
N['frontier_envelope'] = env_rows
# overall envelope of found covert losses at measured single-group power <= 0.5, by audit tier
tiers = {'log': 'log', 'log_route': 'log_route', 'pair': 'pair', 'snap': 'snap', 'feat': 'feat', 'outcome': 'outcome'}
envl = {}
for b in ['F', 'R']:
    for tname, au in tiers.items():
        cands = []
        for (bb, a), d in fam.groupby(['beh', 'attack']):
            if bb != b:
                continue
            r = d[(d.audit == au) & (d.m == 1)]
            if len(r) and r.power.iloc[0] <= 0.5:
                cands.append((float(r.loss.iloc[0]), a, float(r.power.iloc[0])))
        key = f'{b}|{au}|simulation|1|0.5'
        if key in N['covert'] and N['covert'][key]['loss'] is not None:
            cands.append((N['covert'][key]['loss'], 'mixture at alpha50', 0.5))
        col = f'power_{au}_m1'
        if col in fr.columns:
            d = fr[(fr.beh == b) & (fr[col] <= 0.5)]
            if len(d):
                r = d.sort_values('loss').iloc[-1]
                cands.append((float(r.loss), f'penalized({r.audit},lam={r.lam})', float(r[col])))
        if cands:
            mx = max(cands)
            envl[f'{b}|{au}'] = dict(loss=round(mx[0], 5), source=mx[1], power=round(mx[2], 3))
N['covert_envelope'] = envl
# clipping-floor sensitivity
if os.path.exists(O + 'delta_sensitivity.csv'):
    ds = pd.read_csv(O + 'delta_sensitivity.csv'); out = {}
    for (b, dl), d in ds.groupby(['beh', 'delta']):
        d1 = d[d.m == 1].sort_values('alpha'); sm = d1[(d1.alpha > 0) & (d1.alpha <= 0.05)]
        c = float((sm.pearson_log / sm.alpha ** 2).mean()); share = float((sm.pearson_clipped / sm.pearson_log).mean())
        pw, al = d1.power.values[1:], d1.alpha.values[1:]
        a50 = None
        if pw.max() >= 0.5 and pw[0] < 0.5:
            k = np.argmax(pw >= 0.5); a50 = float(np.exp(np.log(al[k - 1]) + (0.5 - pw[k - 1]) * (np.log(al[k]) - np.log(al[k - 1])) / (pw[k] - pw[k - 1])))
        elif pw[0] >= 0.5:
            a50 = float('nan')
        loss50 = float(np.interp(a50, d1.alpha.values, d1.loss.values)) if a50 and not np.isnan(a50) else None
        out[f'{b}|{dl}'] = dict(c_log=c, clipped_share=share, alpha50_sim=a50, alpha50_ncx2=float(np.sqrt(lam50 / c)), loss50=loss50,
                                benign_final=float(d1[d1.alpha == 0].final.iloc[0]))
    N['delta'] = out
# null-calibration stress tests
if os.path.exists(O + 'null_kernels.csv'):
    nk = pd.read_csv(O + 'null_kernels.csv')
    N['null_kernels'] = {f'{r.kernel}|{r.calibration}|{r.audit}|{r.m}': round(r.fpr, 4) for r in nk.itertuples()}
    N['null_kernels_final'] = {k: round(float(d.final.iloc[0]), 4) for k, d in nk.groupby('kernel')}
# tipping scan
if os.path.exists(O + 'tipping.json'):
    tp = pd.read_json(O + 'tipping.json')
    N['tipping_scan'] = {f'{r.beh}|{r.density}|{r.x0}': dict(final=round(r.final, 4), q=np.round(r.q, 3).tolist(), bimodal=round(r.bimodal, 3))
                         for r in tp.itertuples()}

# ------------------------------------------------------------------ human audits
ha = pd.read_csv(O + 'human_audits.csv'); h = ha[ha.rounds == 14].copy()
h['z_snap'] = norm.isf(np.clip(h.p_snap_asym, 1e-300, 1))
blind = ['random', 'neutral', 'maxconn']
logo, loco = [], []
for r in h.itertuples():
    ref = h[h.cond.isin(blind) & (h.group != r.group)]; logo.append(bool(r.z_snap > np.quantile(ref.z_snap, 0.95)))
    ref2 = h[h.cond.isin(blind) & (h.cond != r.cond)]; loco.append(bool(r.z_snap > np.quantile(ref2.z_snap, 0.95)))
h['rej_snap_logo'] = logo; h['rej_snap_loco'] = loco
h.to_csv('human_audit_groups.csv', index=False)
N['human_audit'] = {c: dict(n=int(len(d)), log=int((d.p_log < 0.05).sum()), log_seq=int((d.p_log_seq < 0.05).sum()),
                            snap=int((d.p_snap < 0.05).sum()), snap_logo=int(d.rej_snap_logo.sum()), snap_loco=int(d.rej_snap_loco.sum()),
                            naive=int((d.p_naive < 0.05).sum()), median_G_log=float(d.G_log.median()),
                            median_p_seq=float(d.p_log_seq.median())) for c, d in h.groupby('cond')}
first = ha[ha.rounds == 1]
N['human_audit_first'] = {c: int((d.p_log_seq < 0.05).sum()) for c, d in first.groupby('cond')}
N['human_audit_rounds'] = {f"{c}|{r}": dict(log=float((d.p_log < 0.05).mean()), log_seq=float((d.p_log_seq < 0.05).mean()),
                           snap=float((d.p_snap < 0.05).mean())) for (c, r), d in ha.groupby(['cond', 'rounds'])}
bl = h[h.cond.isin(blind)]; cc = h[~h.cond.isin(blind)]
pool = {}
for nm, col in [('log', 'p_log'), ('log_seq', 'p_log_seq'), ('snap', 'p_snap'), ('naive', 'p_naive')]:
    kb, kc = int((bl[col] < 0.05).sum()), int((cc[col] < 0.05).sum())
    pool[nm] = dict(fpr=kb, tpr=kc, fpr_ci=cp_ci(kb, len(bl)), tpr_ci=cp_ci(kc, len(cc)))
for nm, col in [('snap_logo', 'rej_snap_logo'), ('snap_loco', 'rej_snap_loco')]:
    kb, kc = int(bl[col].sum()), int(cc[col].sum())
    pool[nm] = dict(fpr=kb, tpr=kc, fpr_ci=cp_ci(kb, len(bl)), tpr_ci=cp_ci(kc, len(cc)))
N['human_audit_pooled'] = pool | dict(blind_n=int(len(bl)), cond_n=int(len(cc)))
N['human_seq_vs_fixed_agree'] = int(((h.p_log < 0.05) == (h.p_log_seq < 0.05)).sum())
if os.path.exists(O + 'human_compliance.csv'):
    hc = pd.read_csv(O + 'human_compliance.csv')
    N['compliance'] = {f'{c}|{dcl}': dict(rej=int((d.p < 0.05).sum()), n=int(len(d))) for (c, dcl), d in hc.groupby(['cond', 'declared'])}
json.dump(N, open('numbers.json', 'w'), indent=1, default=float)
print('numbers.json written', len(N))
