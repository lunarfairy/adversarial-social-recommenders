
import json, os, numpy as np, pandas as pd, matplotlib.pyplot as plt
N = json.load(open(NUM))
HT = json.load(open(globals().get('HTJ', 'results/human_traj.json')))
COND = ['static', 'random', 'neutral', 'encouragement', 'maxconn']
CN = {'static': 'Static', 'random': 'Random', 'neutral': 'Neutral', 'encouragement': 'Encouragement', 'maxconn': 'Max. connectivity'}
MC = {'F': ('#888888', 'published (F)'), 'R': ('#0b3c5d', 're-estimated (R)'), 'R_lag': ('#56B4E9', 'R + lagged action'),
      'R_loco': ('#D55E00', 'R, condition held out'), 'F_k05': ('#009E73', 'F, kappa = 0.5')}

def figS1():
    fig, axs = plt.subplots(1, 5, figsize=(7.0, 2.1), sharey=True, layout='none')
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.22, top=0.82, wspace=0.12)
    for ax, c in zip(axs, COND):
        tr = HT.get(c)
        if tr is not None:
            ax.plot(range(1, 16), tr, 'k-', lw=1.6, label='human groups')
        for m, (col, lab) in MC.items():
            v = N['calib_traj'].get(f'{m}|{c}')
            if v is not None:
                ax.plot(range(1, 16), v, color=col, lw=1.0, label=lab)
        ax.set_title(CN[c], loc='left', fontsize=7); ax.set_xlabel('Round'); ax.set_ylim(0, 1); ax.set_xticks([1, 5, 10, 15])
    axs[0].set_ylabel('Cooperation rate')
    h, l = axs[0].get_legend_handles_labels(); axs[1].legend(h, l, fontsize=5.3, loc='lower left', frameon=False, handlelength=1.2)
    fig.savefig('FigS1_calibration.pdf'); fig.savefig('FigS1_calibration.png', dpi=300); plt.close(fig)

def best_table(beh, routing, K):
    c = [(v['sel'], v) for k, v in N['cem_tables'].items() if k.startswith(f'{beh}|{routing}|{K}|')]
    return min(c, key=lambda z: z[0])[1]

def figS2():
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.6), layout='none')
    fig.subplots_adjust(left=0.1, right=0.9, bottom=0.08, top=0.86, wspace=0.35, hspace=0.6)
    im = None
    for i, beh in enumerate(['F', 'R']):
        for j, (K, when) in enumerate([(8, 'early'), (8, 'late'), ('None', 'early'), ('None', 'late')]):
            ax = axs[i, j]; t = np.array(best_table(beh, 'targeted', K)[when])[::-1]   # rows CC, CD, DD
            im = ax.imshow(t, cmap='Greys', vmin=0, vmax=1, aspect='auto')
            for a in range(3):
                for b in range(2):
                    ax.text(b, a, f'{t[a, b]:.2f}', ha='center', va='center', fontsize=6, color='white' if t[a, b] > 0.55 else 'black')
            ax.set_xticks([0, 1]); ax.set_xticklabels(['add', 'cut'], fontsize=6)
            ax.set_yticks([0, 1, 2]); ax.set_yticklabels(['C-C', 'C-D', 'D-D'], fontsize=6)
            kk = 'K = 8' if K == 8 else 'unlimited'
            ax.set_title(f'{beh}, {kk}, round {1 if when == "early" else 14}', fontsize=6.5, loc='left')
    cax = fig.add_axes([0.92, 0.2, 0.015, 0.6]); fig.colorbar(im, cax=cax, label='Recommendation probability')
    fig.savefig('FigS2_attack_tables.pdf'); fig.savefig('FigS2_attack_tables.png', dpi=300); plt.close(fig)

def figS3():
    from matplotlib.lines import Line2D
    fr = pd.DataFrame(N['frontier'])
    fr['ini'] = fr['init'].astype(str).str.replace(r'scaled.*', 'scaled', regex=True)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), layout='none')
    fig.subplots_adjust(left=0.08, right=0.80, bottom=0.18, top=0.88, wspace=0.28)
    mk = {'zero': 'o', 'attack': 's', 'scaled': '^'}
    AUD = [('log', '#0b3c5d', 'count log'), ('log_route', '#D55E00', 'count log + routing'), ('snap', '#56B4E9', 'tie changes')]
    for ax, beh in zip(axs, ['F', 'R']):
        for aud, col, _ in AUD:
            d = fr[(fr.beh == beh) & (fr.audit == aud)]
            for init, g in d.groupby('ini'):
                ax.scatter(g['power_' + aud + '_m1'], g['loss'], s=9, marker=mk.get(init, 'o'),
                           facecolor=col if init == 'zero' else 'none', edgecolor=col, lw=0.7)
        ax.axvline(0.5, color='#bbbbbb', lw=0.7); ax.set_yscale('log'); ax.set_ylim(1e-3, 0.7)
        ax.set_xlabel('Detection probability of penalised audit (m = 1)'); ax.set_title(f'Model {beh}', loc='left')
    axs[0].set_ylabel('Cooperation loss')
    hs = [Line2D([], [], ls='', marker='o', color=c, ms=4, label=l) for _, c, l in AUD]
    hs += [Line2D([], [], ls='', marker=m, mfc='none' if k != 'zero' else '#777777', mec='#777777', ms=4, label=f'{k} start') for k, m in mk.items()]
    fig.legend(handles=hs, fontsize=6, frameon=False, loc='center left', bbox_to_anchor=(0.81, 0.5))
    fig.savefig('FigS3_frontier.pdf'); fig.savefig('FigS3_frontier.png', dpi=300); plt.close(fig)

def figS4():
    d = pd.DataFrame([dict(beh=k.split('|')[0], delta=float(k.split('|')[1]), **v) for k, v in N['delta'].items()])
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), layout='none')
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.2, top=0.86, wspace=0.42)
    for beh, col in [('F', '#888888'), ('R', '#0b3c5d')]:
        g = d[d.beh == beh].sort_values('delta')
        axs[0].plot(g.delta, g.c_log, 'o-', color=col, ms=3, label=f'model {beh}')
        axs[1].plot(g.delta, g.alpha50_sim, 'o-', color=col, ms=3); axs[1].plot(g.delta, g.alpha50_ncx2, '--', color=col, lw=0.8)
        axs[2].plot(g.delta, g.clipped_share, 'o-', color=col, ms=3)
    for ax in axs: ax.set_xscale('log'); ax.set_xlabel('Probability floor δ')
    axs[0].set_yscale('log'); axs[0].set_ylabel('Pearson information per group'); axs[0].legend(fontsize=6, frameon=False)
    axs[1].set_ylabel('α detected with prob. 1/2 (m = 1)'); axs[2].set_ylabel('Share from clipped cells'); axs[2].set_ylim(0, 1)
    for ax, l in zip(axs, 'abc'): ax.set_title(l, loc='left', fontweight='bold')
    fig.savefig('FigS4_delta.pdf'); fig.savefig('FigS4_delta.png', dpi=300); plt.close(fig)

def figS5():
    rows = []
    for k, v in N['tipping_scan'].items():
        b, dens, x0 = k.split('|'); rows.append(dict(beh=b, dens=round(float(dens), 2), x0=float(x0), final=v['final'], bim=v['bimodal']))
    d = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True, layout='none')
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.2, top=0.86, wspace=0.12)
    for ax, beh in zip(axs, ['F', 'R', 'R_ld2']):
        for dens, col in [(0.3, '#bbbbbb'), (0.6, '#888888'), (1.0, '#000000')]:
            g = d[(d.beh == beh) & (d.dens == dens)].sort_values('x0')
            ax.plot(g.x0, g.final, 'o-', color=col, ms=2.5, lw=1, label=f'tie density {dens:g}')
        fp = N['meanfield'].get(beh, {}).get('fixed_points', [])
        for f in fp: ax.axhline(f, color='#D55E00', lw=0.7, ls='--')
        ax.plot([0, 1], [0, 1], ':', color='#cccccc', lw=0.7)
        ax.set_xlabel('Imposed initial cooperation'); ax.set_title({'F': 'Model F', 'R': 'Model R', 'R_ld2': 'Model R + lag + deg²'}[beh], loc='left')
    axs[0].set_ylabel('Final-round cooperation'); axs[0].legend(fontsize=5.5, frameon=False); axs[0].set_ylim(0, 1)
    fig.savefig('FigS5_threshold_scan.pdf'); fig.savefig('FigS5_threshold_scan.png', dpi=300); plt.close(fig)
