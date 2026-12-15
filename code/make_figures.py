"""Regenerate Figures 1-4 and S1-S5 from the supplied results.
usage: python make_figures.py <results_dir> <outdir>
<results_dir> holds out/ (Dataset S1), numbers.json, covert_damage.csv, human_audit_groups.csv and human_traj.json."""
import os, sys
res = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else 'results'); outdir = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else 'figs')
here = os.path.dirname(os.path.abspath(__file__)); os.makedirs(outdir, exist_ok=True); os.chdir(outdir)
g = dict(O=os.path.join(res, 'out') + os.sep, NUM=os.path.join(res, 'numbers.json'), COV=os.path.join(res, 'covert_damage.csv'),
         HAG=os.path.join(res, 'human_audit_groups.csv'), HTJ=os.path.join(res, 'human_traj.json'), __name__='figs')
exec(open(os.path.join(here, 'figures_rev.py'), encoding='utf-8').read(), g)
for f in ['fig1', 'fig2', 'fig3', 'fig4']: g[f]()
exec(open(os.path.join(here, 'figures_si.py'), encoding='utf-8').read(), g)
for f in ['figS1', 'figS2', 'figS3', 'figS4', 'figS5']: g[f]()
print('figures written to', outdir)
