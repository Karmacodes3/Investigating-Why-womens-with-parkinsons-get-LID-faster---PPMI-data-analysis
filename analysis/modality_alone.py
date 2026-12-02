"""
UNINFORMATIVE OR REDUNDANT?  (pre-specified 16 Nov 2026)

Same rows as the main audit (complete benchmark + complete block).
  C_alone   ridge Cox on the modality block ONLY (nested CV, 5 seeds), 95% CI
  C_bench   clinical benchmark;  C_both  benchmark + block
Reading:  C_alone ~ 0.50                     -> the block carries no signal
          C_alone > 0.50 but C_both ~ C_bench -> signal is redundant with clinical variables
Redundancy diagnostics: R2 of each modality feature regressed on the six clinical
variables, and Spearman correlation of the modality-alone risk score with the
benchmark risk score and with each clinical variable.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression

data, blocks, bench = P.load_ppmi(verbose=False)
rng = np.random.default_rng(42)
rows, diag = [], []
for oc, olab in P.OUTCOMES:
    for m, cols in blocks.items():
        d = data.copy(); d["time"], d["ev"] = d["time_" + oc], d["ev_" + oc]
        d = d.dropna(subset=["time", "ev"] + bench); d = d[d.time > 0]; d = d[d[cols].notna().all(axis=1)]
        e, t = d.ev.astype(bool).values, d.time.values
        R = {k: [P.out_of_fold_risk(d[c].values.astype(float), e, t, s) for s in range(P.N_SEEDS)]
             for k, c in {"alone": cols, "bench": bench, "both": bench + cols}.items()}
        C = {k: np.mean([P._cidx(e, t, r) for r in v]) for k, v in R.items()}
        b = []
        for _ in range(1000):
            i = rng.integers(0, len(d), len(d))
            b.append(np.mean([P._cidx(e[i], t[i], r[i]) for r in R["alone"]]))
        lo, hi = np.percentile(b, [2.5, 97.5])
        ra, rb = np.mean(R["alone"], 0), np.mean(R["bench"], 0)
        rho = spearmanr(ra, rb)[0]
        rows.append(dict(outcome=olab, modality=m, n=len(d), events=int(e.sum()), C_alone=C["alone"], lo=lo, hi=hi,
                         C_bench=C["bench"], C_both=C["both"], rho_with_bench=rho))
        print("%-16s %-11s n=%4d ev=%3d | alone %.3f (%.3f, %.3f) | bench %.3f | both %.3f | rho(alone, bench) %+.2f" %
              (olab, m, len(d), e.sum(), C["alone"], lo, hi, C["bench"], C["both"], rho), flush=True)
        if oc == "dysk":
            Z = (d[bench] - d[bench].mean()) / d[bench].std()
            for c in cols:
                if d[c].std() == 0: continue
                r2 = LinearRegression().fit(Z, d[c]).score(Z, d[c])
                cors = {v: spearmanr(d[c], d[v])[0] for v in bench}
                top = max(cors, key=lambda k: abs(cors[k]))
                diag.append(dict(modality=m, feature=c, R2_on_clinical=r2, strongest=top, rho=cors[top]))
pd.DataFrame(rows).to_csv("redundancy_results.csv", index=False)
print("\nHow much of each modality feature do the six clinical variables explain? (any-dyskinesia rows)")
print(pd.DataFrame(diag).round(3).to_string(index=False))
pd.DataFrame(diag).to_csv("redundancy_feature_overlap.csv", index=False)
