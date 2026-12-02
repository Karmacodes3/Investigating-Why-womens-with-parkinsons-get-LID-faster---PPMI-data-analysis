"""Added check (not pre-specified): is there more subgroup structure in the cube than chance?
All eligible patients (both halves). Statistic: number of iceberg cells (COUNT >= 30) whose rate
differs from the overall rate at binomial p < 0.01. Null: 200 permutations of the outcome.
Run for all 11 dimensions, for the 6 clinical dimensions, and for the 5 non-clinical ones."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aoi_buc_data as Q, buc as B
from scipy.stats import binom
CLIN = ["age", "sex", "weight", "LD mg/kg", "OFF UPDRS-III", "first drug", "regimen at LD"]
BIO = ["putamen SBR", "SAA", "MoCA", "SCOPA-AUT"]
def stat(X, y, cube, minsup=30):
    p0 = y.mean(); cnt = 0
    for cell, (n, s) in cube.items():
        if n < minsup or all(v == "*" for v in cell): continue
        pl = binom.cdf(s, n, p0); pu = binom.sf(s - 1, n, p0)
        cnt += min(1, 2 * min(pl, pu)) < 0.01
    return cnt
for oc in ["dyskinesia by 3y", "wearing-off by 3y"]:
    y_all = Q.OUTS[oc]; idx = y_all.index[y_all.notna()]
    for lab, dims in [("all 11 dimensions", B.DIMS), ("clinical + treatment only", CLIN), ("biological / non-motor only", BIO)]:
        X = Q.L1.loc[idx, dims].astype(object).where(Q.L1.loc[idx, dims].notna(), None).values; y = y_all[idx].values.astype(int)
        cube = B.buc(X, y, 30); obs = stat(X, y, cube)
        rng = np.random.default_rng(0); null = []
        for _ in range(200):
            yp = rng.permutation(y); null.append(stat(X, yp, B.buc(X, yp, 30)))
        null = np.array(null)
        print("%-18s %-28s n=%d | iceberg cells %4d | cells deviating at p<0.01: observed %3d, chance %.1f (95%% up to %d) | permutation p=%.3f"
              % (oc, lab, len(y), len(cube) - 1, obs, null.mean(), np.percentile(null, 95), (np.sum(null >= obs) + 1) / 201), flush=True)
