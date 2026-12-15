"""Write a compact sample of the per-group audit pools (first 5,000 groups of selected pools) so that
audit statistics can be recomputed without re-running the stealth stage."""
import numpy as np, os
OUT = 'out'; keep = {}
for b in ['F', 'R']:
    for lab in ['null_cal', 'null_val', 'alpha_0.01', 'alpha_0.05', 'tm_own', 'tm_own_targeted', 'route_targeted']:
        p = f'{OUT}/stealth/{b}_{lab}.npz'
        if os.path.exists(p):
            z = np.load(p)
            for k in ['L', 'Cc', 'Rt', 'feat', 'final']:
                keep[f'{b}|{lab}|{k}'] = z[k][:5000]
np.savez_compressed(f'{OUT}/pool_sample.npz', **keep)
print('pool sample', len(keep))
