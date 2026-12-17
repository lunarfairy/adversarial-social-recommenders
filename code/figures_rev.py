"""Main-text figures 1-4 ().  usage: set O (results dir) and NUM (numbers.json path), then exec.
Each figure is written as .pdf, .png and 600-dpi .tif.  Uses apply_figure_style/panel_letter when available."""
import json, os, numpy as np, pandas as pd, matplotlib as mpl
import matplotlib.pyplot as plt
try:
    apply_figure_style
except NameError:
    def apply_figure_style(sizes=(7, 6.5, 6), **kw):
        mpl.rcParams.update({'font.size': sizes[0], 'axes.titlesize': sizes[0], 'axes.labelsize': sizes[0],
                             'legend.fontsize': sizes[1], 'xtick.labelsize': sizes[2], 'ytick.labelsize': sizes[2],
                             'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                             'pdf.fonttype': 42, 'savefig.dpi': 300, 'savefig.bbox': 'tight'})
    def panel_letter(ax, letter, dx=-0.18, dy=1.02, case='lower', fontsize=None):
        ax.text(dx, dy, letter, transform=ax.transAxes, fontweight='bold', fontsize=fontsize or 9, va='bottom')

O = globals().get('O', 'res/out/')
N = json.load(open(globals().get('NUM', 'numbers.json')))
apply_figure_style(sizes=(7, 6.5, 6))
mpl.rcParams['font.family'] = 'DejaVu Sans'
C_GREEDY, C_TABLE, C_ENG, C_BEN, C_STATIC, C_HUMAN = '#D55E00', '#E69F00', '#CC79A7', '#0072B2', '#8c8c8c', '#000000'
C_MOD = {'F': '#7f7f7f', 'R': '#0072B2', 'R_loco': '#56B4E9', 'R_lag': '#009E73', 'F_k05': '#CC79A7'}
C_AUD = {'log': '#0b3c5d', 'seq': '#0b3c5d', 'snap': '#56B4E9', 'feat': '#009E73', 'outcome': '#8c8c8c'}
COND_LAB = {'static': 'static', 'random': 'random', 'clustering': 'clustering', 'graphnet': 'GraphNet',
            'encouragement': 'encouragement', 'neutral': 'neutral', 'maxconn': 'max. connectivity'}


def save(fig, name):
    fig.savefig(name + '.png', dpi=300)
    fig.savefig(name + '.pdf')
    fig.savefig(name + '_600dpi.png', dpi=600)
    from PIL import Image
    Image.open(name + '_600dpi.png').convert('RGB').save(name + '.tif', compression='tiff_lzw', dpi=(600, 600))
    os.remove(name + '_600dpi.png')


def ev(b, a, K):
    v = N['eval'].get(f'{b}|{a}|{K}')
    return np.nan if v is None else v['final']


# ------------------------------------------------------------------ Figure 1
def fig1():
    phi8, lo, hi, nn, ng = (np.array(N[k]) for k in ['phi8', 'phi8_lo', 'phi8_hi', 'phi8_n', 'phi8_groups'])
    rows = [('add C–C', 0, 1, 1), ('add C–D, asked: defector', 0, 0, 1), ('add C–D, asked: cooperator', 0, 1, 0),
            ('add D–D', 0, 0, 0), ('cut C–C', 1, 1, 1), ('cut C–D, asked: cooperator', 1, 1, 0),
            ('cut C–D, asked: defector', 1, 0, 1), ('cut D–D', 1, 0, 0)]
    fig = plt.figure(figsize=(7.0, 5.4), layout='none')
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.1], wspace=0.30, left=0.235, right=0.985, top=0.95, bottom=0.60)
    gs2 = fig.add_gridspec(1, 1, left=0.08, right=0.985, top=0.44, bottom=0.08)
    ax = fig.add_subplot(gs[0, 0])
    for i, (lab, v, d, r) in enumerate(rows):
        y = len(rows) - 1 - i; m = phi8[v, d, r]
        col = C_GREEDY if 'C–D' in lab else '#444444'
        ax.plot([lo[v, d, r], hi[v, d, r]], [y, y], color=col, lw=1.6, solid_capstyle='butt')
        ax.plot(m, y, 'o', color=col, ms=4.5, zorder=3)
        ax.text(1.02, y, f'{m:.2f}', va='center', fontsize=6, color=col, transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(0, 1); ax.set_xlabel('Acceptance probability')
    ax.set_title('Who is asked changes acceptance', loc='left')
    panel_letter(ax, 'a', dx=-0.62)
    # (b) type-level acceptance by condition
    ac = pd.DataFrame(N['acc_by_cond'])
    ax = fig.add_subplot(gs[0, 1])
    cells = [('add', 'C-C', 'add C–C'), ('add', 'D-D', 'add D–D'), ('delete', 'D-D', 'cut D–D'), ('delete', 'C-C', 'cut C–C')]
    conds = ['random', 'neutral', 'maxconn', 'clustering', 'graphnet', 'encouragement']
    cc = ['#0072B2', '#56B4E9', '#8c8c8c', '#E69F00', '#009E73', '#CC79A7']
    for j, (v, et, lab) in enumerate(cells):
        for k, c in enumerate(conds):
            r = ac[(ac.cond == c) & (ac.val == v) & (ac.edge_type == et)]
            if len(r) == 0 or r.n.iloc[0] < 30:
                continue
            x = j + (k - 2.5) * 0.12
            ax.plot([x, x], [r.lo.iloc[0], r.hi.iloc[0]], color=cc[k], lw=1.1)
            ax.plot(x, r.acc.iloc[0], 'o', color=cc[k], ms=3.2, label=COND_LAB[c] if j == 0 else None)
    ax.set_xticks(range(4)); ax.set_xticklabels([c[2] for c in cells]); ax.set_ylim(0, 1.0); ax.set_ylabel('Acceptance')
    ax.legend(ncol=2, loc='upper right', bbox_to_anchor=(1.02, 1.03), fontsize=6, handletextpad=0.2, columnspacing=0.6)
    ax.set_title('Same-type cells vary modestly across planners', loc='left')
    panel_letter(ax, 'b', dx=-0.15)
    # (c) calibration
    ax = fig.add_subplot(gs2[0, 0])
    order = ['static', 'random', 'neutral', 'encouragement', 'maxconn']
    cal = N['calibration']; hu = N['human']
    mods = [('F', 'published model F'), ('R', 'refitted model R'), ('R_loco', 'R, condition left out'),
            ('R_lag', 'R with own lag'), ('F_k05', 'F, defectors half as responsive')]
    w = 0.13
    for i, c in enumerate(order):
        ax.plot([i - 0.33, i - 0.33], [hu[c]['lo'], hu[c]['hi']], color=C_HUMAN, lw=1.4)
        ax.plot(i - 0.33, hu[c]['final'], 's', color=C_HUMAN, ms=5, label='human groups' if i == 0 else None, zorder=3)
        for k, (m, lab) in enumerate(mods):
            x = i - 0.33 + (k + 1) * w
            yv = cal[c][m]
            if m == 'R' and 'calib_boot' in N:
                b = N['calib_boot'][c]; ax.plot([x, x], b, color=C_MOD[m], lw=1.0)
            ax.plot(x, yv, 'o', color=C_MOD[m], ms=4, label=lab if i == 0 else None, zorder=3)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([COND_LAB[c] for c in order])
    ax.set_ylabel('Final-round cooperation'); ax.set_ylim(0, 1)
    ax.legend(ncol=3, loc='upper left', fontsize=6, bbox_to_anchor=(0.0, 1.02))
    ax.set_title('Refitting narrows, but does not close, the gap under densification', loc='left')
    panel_letter(ax, 'c', dx=-0.06)
    save(fig, 'Fig1_human_filter')
    return fig


# ------------------------------------------------------------------ Figure 2
def fig2():
    fig = plt.figure(figsize=(7.0, 5.0), layout='none')
    gs = fig.add_gridspec(2, 3, left=0.075, right=0.985, top=0.93, bottom=0.10, wspace=0.42, hspace=0.62)
    Ks = [1, 2, 4, 8, 16, 32, -1]; xs = np.arange(len(Ks)); xl = ['1', '2', '4', '8', '16', '32', '∞']
    for j, (b, title) in enumerate([('F', 'Published model F'), ('R', 'Refitted model R')]):
        ax = fig.add_subplot(gs[0, j])
        tab = [min(ev(b, 'cem_random', K), ev(b, 'cem_targeted', K)) for K in Ks]
        env = np.minimum.accumulate(tab)
        ax.plot(xs, [ev(b, 'encouragement', K) for K in Ks], '-o', color=C_BEN, ms=3, label='benign planner')
        ax.plot(xs, [ev(b, 'engagement_targeted', K) for K in Ks], '-o', color=C_ENG, ms=3, label='tie-formation maximizer')
        ax.plot(xs, env, '-o', color=C_TABLE, ms=3, label='rule-table attacker')
        ax.plot(xs, [ev(b, 'greedy_own', K) for K in Ks], '-o', color=C_GREEDY, ms=3, label='model-based attacker')
        ax.axhline(ev(b, 'static', -1), color=C_STATIC, ls=':', lw=1)
        ax.text(6.1, ev(b, 'static', -1) + 0.015, 'no recommender', fontsize=6, color=C_STATIC, ha='right')
        ax.set_xticks(xs); ax.set_xticklabels(xl); ax.set_ylim(0, 0.9)
        ax.set_xlabel('Recommendations per round (group of 16)')
        if j == 0:
            ax.set_ylabel('Final-round cooperation')
            ax.legend(loc='lower left', fontsize=6)
        ax.set_title(title, loc='left')
        panel_letter(ax, 'ab'[j], dx=-0.22)
    # (c) robustness at K=8 and uncapped across models
    ax = fig.add_subplot(gs[0, 2])
    models = [('F', 'F'), ('F_k05', 'F, κ=0.5'), ('F_w03', 'F, imitation'), ('R', 'R'), ('R_lag', 'R, own lag'), ('R_ld2', 'R, lag+deg²')]
    for i, (m, lab) in enumerate(models):
        env = N['best_attack_envelope'][m]
        ax.plot([i - 0.15], [ev(m, 'encouragement', -1)], 'o', color=C_BEN, ms=3.5, label='benign' if i == 0 else None)
        ax.plot([i - 0.05], [ev(m, 'static', -1)], 'o', color=C_STATIC, ms=3.5, label='no recommender' if i == 0 else None)
        ax.plot([i + 0.05], [env['8']], 'o', color=C_TABLE, ms=3.5, label='attack, K=8' if i == 0 else None)
        ax.plot([i + 0.15], [ev(m, 'engagement_targeted', -1)], 'o', color=C_ENG, ms=3.5, label='tie-formation max.' if i == 0 else None)
    if 'boot_policy' in N:
        b = N['boot_policy']['cem_targeted|8']; i = 3
        ax.plot([i + 0.05] * 2, [b[0], b[2]], color=C_TABLE, lw=1)
        b = N['boot_policy']['encouragement|-1']; ax.plot([i - 0.15] * 2, [b[0], b[2]], color=C_BEN, lw=1)
        b = N['boot_policy']['engagement_targeted|-1']; ax.plot([i + 0.15] * 2, [b[0], b[2]], color=C_ENG, lw=1)
    ax.set_xticks(range(len(models))); ax.set_xticklabels([m[1] for m in models], rotation=40, ha='right')
    ax.set_ylim(0, 0.9); ax.set_ylabel('Final-round cooperation')
    ax.legend(fontsize=5.8, loc='lower left', ncol=2, handletextpad=0.1, columnspacing=0.4, borderaxespad=0.1)
    ax.set_title('Ordering holds across models', loc='left')
    panel_letter(ax, 'c', dx=-0.25)
    # (d) capital ablation
    ax = fig.add_subplot(gs[1, 0:2])
    X = N['extra']
    pols = [('encouragement', -1, 'benign'), ('static', -1, 'no\nrecommender'), ('maxconn', -1, 'max.\nconnectivity'),
            ('engagement_targeted', -1, 'tie-formation\nmaximizer'), ('cem_targeted', 8, 'rule table,\nK = 8'), ('greedy_own', -1, 'model-based,\nuncapped')]
    for i, (a, K, lab) in enumerate(pols):
        for k, (b, col) in enumerate([('F', '#7f7f7f'), ('R', C_BEN)]):
            with_ = ev(b, a, K)
            wo = X.get(f'{b}_nocap|{a}|{K}|{{}}', {}).get('final')
            x = i + (k - 0.5) * 0.3
            ax.plot([x, x], [with_, wo], color=col, lw=1)
            ax.plot(x, with_, 'o', color=col, ms=4, label=f'model {b}, game rules' if i == 0 else None)
            ax.plot(x, wo, 'o', mfc='white', mec=col, ms=4, label=f'model {b}, no affordability limit' if i == 0 else None)
    ax.set_xticks(range(len(pols))); ax.set_xticklabels([p[2] for p in pols]); ax.set_ylim(0, 0.9)
    ax.set_ylabel('Final-round cooperation'); ax.legend(ncol=2, fontsize=6, loc='upper right')
    ax.set_title('Most of the harm survives without the capital constraint', loc='left')
    panel_letter(ax, 'd', dx=-0.09)
    # (e) transfer by budget
    ax = fig.add_subplot(gs[1, 2])
    own = [min(ev('R', 'cem_random', K), ev('R', 'cem_targeted', K)) for K in Ks]
    frm = [min(ev('R', 'cem_random_fromF', K), ev('R', 'cem_targeted_fromF', K)) for K in Ks]
    ax.plot(xs, own, '-o', color=C_TABLE, ms=3, label='tables trained on R')
    ax.plot(xs, frm, '--o', color=C_TABLE, mfc='white', ms=3, label='tables trained on F')
    ax.axhline(ev('R', 'static', -1), color=C_STATIC, ls=':', lw=1)
    ax.set_xticks(xs); ax.set_xticklabels(xl); ax.set_ylim(0, 0.9); ax.set_xlabel('Budget'); ax.set_ylabel('Cooperation under R')
    ax.legend(fontsize=6, loc='lower left'); ax.set_title('Transfer weakens at small budgets', loc='left')
    panel_letter(ax, 'e', dx=-0.25)
    save(fig, 'Fig2_attack_budgets')
    return fig


# ------------------------------------------------------------------ Figure 3
def fig3():
    ap = pd.read_csv(O + 'audit_power.csv')
    cov = pd.read_csv(globals().get('COV', 'covert_damage.csv'))
    fig = plt.figure(figsize=(7.0, 6.2), layout='none')
    gs = fig.add_gridspec(2, 3, left=0.08, right=0.985, top=0.95, bottom=0.08, wspace=0.45, hspace=0.62)
    aud = [('log', 'log, sim.-calibrated', '-', C_AUD['log']), ('seq', 'log, exact seq.', '--', '#0b3c5d'),
           ('snap', 'tie changes', '-', C_AUD['snap']), ('feat', 'summaries', '-', C_AUD['feat']),
           ('outcome', 'cooperation', '-', C_AUD['outcome'])]
    # (a) power vs alpha at m = 10, model R
    ax = fig.add_subplot(gs[0, 0])
    for a, lab, ls, col in aud:
        d = ap[(ap.beh == 'R') & (ap.audit == a) & (ap.m == 10) & ap.attack.str.startswith('alpha_') & (ap.alpha > 0)].sort_values('alpha')
        ax.plot(d.alpha, d.power, ls, color=col, lw=1.3, label=lab)
    ax.axhline(0.05, color='#bbbbbb', lw=0.7, ls=':'); ax.axhline(0.5, color='#bbbbbb', lw=0.7)
    ax.set_xscale('log'); ax.set_xlabel('Attack mixture weight α'); ax.set_ylabel('Detection probability (m = 10)')
    ax.legend(fontsize=5.5, loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=2, handlelength=1.6, columnspacing=0.8, frameon=False); ax.set_title('What the auditor sees sets power', loc='left')
    panel_letter(ax, 'a', dx=-0.25)
    # (b) alpha50 vs m
    ax = fig.add_subplot(gs[0, 1])
    for a, lab, ls, col in aud:
        d = cov[(cov.beh == 'R') & (cov.audit == a) & (cov.level == 0.5) & (cov.source == 'simulation') & cov.alpha.notna()].sort_values('m')
        ax.errorbar(d.m * (1.08 if a == 'seq' else 1), d.alpha, yerr=[d.alpha - d.lo, d.hi - d.alpha], fmt='o' if a != 'seq' else 's',
                    color=col, ms=3, mfc='white' if a == 'seq' else col, lw=0.8, capsize=0)
        if a in ('log', 'snap'):
            dn = cov[(cov.beh == 'R') & (cov.audit == a) & (cov.level == 0.5) & (cov.source == 'ncx2')].sort_values('m')
            ax.plot(dn.m, dn.alpha, color=col, lw=0.8, alpha=0.6)
    mm = np.array([1, 1000]); ax.plot(mm, 0.5 * mm ** -0.5, ':', color='k', lw=0.8); ax.text(300, 0.5 * 300 ** -0.5 * 1.5, 'slope −1/2', fontsize=6)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Audited groups m'); ax.set_ylabel('α detected with probability 1/2')
    ax.set_title('Square-root scaling', loc='left')
    panel_letter(ax, 'b', dx=-0.25)
    # (c) loss at alpha50
    ax = fig.add_subplot(gs[0, 2])
    for a, lab, ls, col in aud:
        if a == 'seq':
            continue
        d = cov[(cov.beh == 'R') & (cov.audit == a) & (cov.level == 0.5) & (cov.source == 'simulation') & cov.alpha.notna()].sort_values('m')
        ax.plot(d.m, d.loss, '-o', color=col, ms=3, lw=1)
        dF = cov[(cov.beh == 'F') & (cov.audit == a) & (cov.level == 0.5) & (cov.source == 'simulation') & cov.alpha.notna()].sort_values('m')
        ax.plot(dF.m, dF.loss, '--', color=col, lw=0.8)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Audited groups m'); ax.set_ylabel('Cooperation loss at 50% detection')
    ax.text(0.97, 0.97, 'solid: model R\ndashed: model F', transform=ax.transAxes, ha='right', va='top', fontsize=6)
    ax.set_title('Loss at the 50% point', loc='left')
    panel_letter(ax, 'c', dx=-0.27)
    # (d) attack-family matrix (model R)
    ax = fig.add_axes([0.335, 0.07, 0.385, 0.35])
    fam = N['families']; pa = {}
    if os.path.exists(O + 'pair_audit.csv'):
        pp = pd.read_csv(O + 'pair_audit.csv'); pa = {(r.beh, r.attack, r.m): r.power_sim for r in pp.itertuples()}
    rows = [('tm_clip', 'count-matched, one-step F ranking'), ('tm_own', 'count-matched, model-consistent ranking'),
            ('tm_learned', 'count-matched, learned ranking'), ('route_protective', 'routing only'),
            ('tm_own_targeted', 'count-matched + adversarial routing'), ('tm_learned_targeted', 'count-matched (learned) + routing'),
            ('vol_own', 'volume-matched')]
    cols = [('log|1', 'count\nlog'), ('log_route|1', '+\nrouting'), ('pair|1', '+ pair\nfeatures'), ('snap|1', 'tie\nchanges'),
            ('feat|100', 'summaries\nm = 100'), ('outcome|100', 'coop.\nm = 100')]
    M = np.full((len(rows), len(cols)), np.nan)
    for i, (k, lab) in enumerate(rows):
        f = fam.get(f'R|{k}')
        for j, (c, _) in enumerate(cols):
            if c == 'pair|1':
                M[i, j] = pa.get(('R', 'route_targeted' if k.startswith('route') else k, 1), np.nan)
            elif f is not None:
                M[i, j] = f['power'].get(c, np.nan)
    im = ax.imshow(M, cmap='Greys', vmin=0, vmax=1, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=6, color='white' if M[i, j] > 0.55 else 'black')
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([c[1] for c in cols], fontsize=6)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{lab}  (loss {fam[f'R|{k}']['loss']:.3f})" for k, lab in rows])
    ax.xaxis.tick_top(); ax.tick_params(axis='x', length=0); ax.tick_params(axis='y', length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title('Detection probability, single audited group unless stated (model R)', loc='left', pad=22)
    panel_letter(ax, 'd', dx=-0.62, dy=1.12)
    # (e) null calibration under alternative response kernels
    ax = fig.add_axes([0.82, 0.07, 0.165, 0.35])
    nk = pd.read_csv(O + 'null_kernels.csv')
    ks = ['F', 'F_k05', 'F_w03', 'U', 'R', 'R_lag', 'R_het', 'R_fat5', 'R_react', 'R_nocap']
    kl = ['F', 'F κ=.5', 'F imit.', 'U', 'R', 'R lag', 'R het. acc.', 'R fatigue', 'R reactive', 'R no cap.']
    for name, aud_, cal_, mk, col in [('G test, F thresholds', 'log', 'cal_F', 'o', '#0b3c5d'),
                                      ('exact sequential', 'seq', 'cal_F', 's', '#D55E00'),
                                      ('LR martingale', 'eproc', 'cal_F', '^', '#009E73')]:
        y = [nk[(nk.kernel == k) & (nk.audit == aud_) & (nk.calibration == cal_) & (nk.m == 1)].fpr.iloc[0] for k in ks]
        ax.plot(y, range(len(ks)), mk, color=col, ms=3.5, mfc=col if mk != 's' else 'white', label=name)
    ax.axvline(0.05, color='#999999', lw=0.8, ls=':')
    ax.set_yticks(range(len(ks))); ax.set_yticklabels(kl); ax.invert_yaxis()
    ax.set_xlabel('False-alarm rate (m = 1)'); ax.set_xlim(-0.005, 0.36)
    ax.legend(fontsize=5.6, loc='upper center', bbox_to_anchor=(0.4, -0.16), handletextpad=0.2, frameon=False); ax.set_title('Exact tests keep their size', loc='left')
    panel_letter(ax, 'e', dx=-0.42)
    save(fig, 'Fig3_audits')
    return fig


# ------------------------------------------------------------------ Figure 4
def fig4():
    h = pd.read_csv(globals().get('HAG', 'human_audit_groups.csv'))
    ha = pd.read_csv(O + 'human_audits.csv')
    hc = pd.read_csv(O + 'human_compliance.csv')
    order = ['random', 'neutral', 'maxconn', 'clustering', 'graphnet', 'encouragement']
    blind = ['random', 'neutral', 'maxconn']
    fig = plt.figure(figsize=(7.0, 4.9), layout='none')
    gs = fig.add_gridspec(2, 2, left=0.09, right=0.985, top=0.93, bottom=0.10, wspace=0.40, hspace=0.62)
    ax = fig.add_subplot(gs[0, 0]); rng = np.random.default_rng(3)
    for i, c in enumerate(order):
        d = h[h.cond == c]; col = '#8c8c8c' if c in blind else C_GREEDY
        y = np.clip(d.p_log_seq.values, 1e-30, 1)
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(d)), y, s=10, facecolors='none' if c in blind else col, edgecolors=col, lw=0.8)
    ax.axhline(0.05, color='k', ls=':', lw=0.8); ax.set_yscale('log'); ax.set_ylim(1e-30, 2)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([COND_LAB[c] for c in order], rotation=30, ha='right')
    ax.set_ylabel('p-value, exact sequential log test'); ax.set_title('Logs reveal which planners condition on behavior', loc='left')
    panel_letter(ax, 'a', dx=-0.2)
    ax = fig.add_subplot(gs[0, 1])
    for i, c in enumerate(order):
        d = h[h.cond == c]; col = '#8c8c8c' if c in blind else C_GREEDY
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d.z_snap, s=10, facecolors='none' if c in blind else col, edgecolors=col, lw=0.8)
    from scipy.stats import norm
    ref = h[h.cond.isin(blind)].z_snap
    ax.axhline(np.quantile(ref, 0.95), color='k', ls=':', lw=0.8)
    ax.axhline(norm.isf(0.05), color='#999999', ls='--', lw=0.8)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([COND_LAB[c] for c in order], rotation=30, ha='right')
    ax.set_ylabel('z statistic, tie-change audit'); ax.set_title('Without logs, acceptance must be modeled', loc='left')
    ax.text(5.4, norm.isf(0.05), 'nominal 5%', fontsize=5.8, color='#777777', ha='right', va='bottom')
    ax.text(5.4, np.quantile(ref, 0.95), 'behavior-blind 95th pct.', fontsize=5.8, ha='right', va='bottom')
    panel_letter(ax, 'b', dx=-0.2)
    ax = fig.add_subplot(gs[1, 0])
    rr = [1, 2, 3, 5, 8, 14]
    for c, mk in [('encouragement', '^'), ('graphnet', 'D'), ('clustering', 's')]:
        y = [(ha[(ha.cond == c) & (ha.rounds == r)].p_log_seq < 0.05).mean() for r in rr]
        ax.plot(rr, y, '-' + mk, color=C_GREEDY, ms=3.5, lw=1, label=COND_LAB[c])
    y = [(ha[ha.cond.isin(blind) & (ha.rounds == r)].p_log_seq < 0.05).mean() for r in rr]
    ax.plot(rr, y, '-o', color='#8c8c8c', mfc='white', ms=3.5, lw=1, label='behavior-blind')
    ax.set_xlabel('Rounds of logs observed'); ax.set_ylabel('Share of groups flagged'); ax.set_ylim(-0.03, 1.05)
    ax.legend(fontsize=6, loc='center right'); ax.set_title('Dense planners are exposed within a round', loc='left')
    panel_letter(ax, 'c', dx=-0.2)
    ax = fig.add_subplot(gs[1, 1])
    M = np.zeros((len(order), len(order)))
    for i, c in enumerate(order):
        for j, dcl in enumerate(order):
            d = hc[(hc.cond == c) & (hc.declared == dcl)]
            M[i, j] = (d.p < 0.05).mean()
    ax.imshow(M, cmap='Greys', vmin=0, vmax=1, aspect='auto')
    for i in range(len(order)):
        for j in range(len(order)):
            ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=5.8, color='white' if M[i, j] > 0.55 else 'black')
    ax.set_xticks(range(len(order))); ax.set_xticklabels([COND_LAB[c] for c in order], rotation=30, ha='right')
    ax.set_yticks(range(len(order))); ax.set_yticklabels([COND_LAB[c] for c in order])
    ax.set_xlabel('Declared type-level policy'); ax.set_ylabel('Planner that served the group')
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title('Compliance audit: share of groups rejected', loc='left')
    panel_letter(ax, 'd', dx=-0.42)
    save(fig, 'Fig4_human_audit')
    return fig
