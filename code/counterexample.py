"""Exact enumeration for SI section S2: fixed-path resampling versus the sequential test.
Round 1: n1 = 10 opportunities, each recommended with probability 1/2 under the declared policy.
Round 2: n2 = g(k1) opportunities (the response kernel makes the second round depend on round 1).
Statistic: sum over rounds of (k - n/2)^2 / (n/4).  Fixed-path test: resample both rounds from the
declared policy holding the observed n2 fixed; randomized tie-breaking; level 0.05."""
import json, numpy as np
from scipy.stats import binom, chi2
def stat(k, n): return (k - n / 2) ** 2 / (n / 4) if n > 0 else 0.0
def fixed_path_size(n1, g, a=0.05):
    rej = 0.0
    for k1 in range(n1 + 1):
        n2 = g(k1); pk1 = binom.pmf(k1, n1, .5)
        for k2 in range(n2 + 1):
            pr = pk1 * binom.pmf(k2, n2, .5); To = stat(k1, n1) + stat(k2, n2); gt = eq = 0.0
            for a1 in range(n1 + 1):
                for a2 in range(n2 + 1):
                    v = stat(a1, n1) + stat(a2, n2); w = binom.pmf(a1, n1, .5) * binom.pmf(a2, n2, .5)
                    if v > To + 1e-12: gt += w
                    elif abs(v - To) <= 1e-12: eq += w
            rej += pr * (0.0 if gt > a else min(1.0, (a - gt) / eq))
    return rej
def round_p(k, n, u):
    if n == 0: return u
    ks = np.arange(n + 1); w = binom.pmf(ks, n, .5); s = np.array([stat(x, n) for x in ks]); s0 = stat(k, n)
    return w[s > s0 + 1e-12].sum() + u * w[np.abs(s - s0) <= 1e-12].sum()
def sequential_size_mc(n1, g, a=0.05, reps=400000, seed=1):
    rng = np.random.default_rng(seed); rej = 0
    for _ in range(reps):
        k1 = rng.binomial(n1, .5); n2 = g(k1); k2 = rng.binomial(n2, .5) if n2 > 0 else 0
        p1 = round_p(k1, n1, rng.random()); p2 = round_p(k2, n2, rng.random())
        rej += chi2.sf(-2 * (np.log(p1) + np.log(p2)), 4) <= a
    return rej / reps
designs = {'independent (n2 = 10)': lambda k: 10,
           'n2 = 0 if |k1 - 5| >= 3, else 20': lambda k: 0 if abs(k - 5) >= 3 else 20,
           'n2 = 1 if |k1 - 5| >= 2, else 30': lambda k: 1 if abs(k - 5) >= 2 else 30,
           'n2 = 30 if |k1 - 5| >= 2, else 1': lambda k: 30 if abs(k - 5) >= 2 else 1}
out = {d: dict(fixed_path=fixed_path_size(10, g), sequential_mc=sequential_size_mc(10, g, reps=100000)) for d, g in designs.items()}
json.dump(out, open('counterexample.json', 'w'), indent=1)
print(out)
