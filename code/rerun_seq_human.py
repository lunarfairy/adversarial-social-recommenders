"""Re-run the sequential retrospective test on the human logs after the revision that keeps the number
of combined per-round p-values fixed (non-informative rounds contribute U(0,1) p-values).
Updates out/human_audits.csv columns p_log_seq and rounds_used."""
import sys, numpy as np, pandas as pd
import empirical as EM, audits as AU
OUT = sys.argv[1] if len(sys.argv) > 1 else 'out'
ha = pd.read_csv(f'{OUT}/human_audits.csv')
rows = []
for grp, o in EM.ARR.items():
    if o['cond'] == 'static':
        continue
    rng = np.random.default_rng(5000 + int(grp))
    st, ty, rc, nx = EM.human_arrays(o)
    for r in EM.ROUNDS_R:
        p, used, _ = AU.seq_perm_test(st, ty, rc, EM.NPERM_SEQ, rng, None if r == 14 else r)
        rows.append(dict(group=int(grp), rounds=r, p_log_seq=p, rounds_used=used))
new = pd.DataFrame(rows)
ha = ha.drop(columns=['p_log_seq', 'rounds_used']).merge(new, on=['group', 'rounds'], how='left')
ha.to_csv(f'{OUT}/human_audits.csv', index=False)
print(ha.groupby(['cond']).apply(lambda d: (d[d.rounds == 14].p_log_seq <= 0.05).sum()).to_dict())
