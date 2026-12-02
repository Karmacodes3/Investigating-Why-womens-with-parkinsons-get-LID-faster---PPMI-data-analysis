"""
HUI-WALTER LATENT CLASS ANALYSIS   (plan fixed 17 Nov 2026, before fitting)

No transition model at all: each visit is treated on its own.
  unit         post-levodopa visit with both measures (patient report, examiner item)
  tests        T1 patient report positive (4.1 or 4.2 > 0); T2 examiner saw dyskinesia
  latent       dyskinesia present at that visit (yes/no)
  assumptions  sensitivity and specificity equal across populations; prevalence differs;
               errors independent given the latent class
  primary      populations = time since levodopa 0-2 / 2-5 / 5+ years
               (9 data df, 7 parameters -> 2 df goodness-of-fit)
  secondary    populations = sex; = enrolment era (both exactly identified)
               populations = band x sex (18 df, 10 parameters)
               primary + conditional dependence among true positives (1 df left)
               primary with sensitivities free by band (9 parameters, 0 df)
  intervals    500-resample bootstrap of PATIENTS (visits are clustered)
Comparison: two-state HMM (binary report) and the three-state HMM's implied
visit-level rates for "any dyskinesia", per band.
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hmm_three_state as H
from scipy.optimize import minimize
from scipy.stats import chi2
from scipy.special import expit, logit

v = H.v[H.v.y2.notna()].copy()
v["t1"] = (v.y1 > 0).astype(int); v["t2"] = v.y2.astype(int)
v["band"] = np.digitize(v.t, [2, 5])
v["female"] = H.data.female.reindex(v.PATNO).values
v["era"] = (P_ := H.P)._dt(H.data.ENROLL_DATE).dt.year.reindex(v.PATNO).values > 2015
v = v[v.female.notna()].reset_index(drop=True)


def counts(df, pop):
    g = df.groupby([pop, "t1", "t2"]).size().unstack([1, 2], fill_value=0)
    return g.reindex(columns=pd.MultiIndex.from_product([[0, 1], [0, 1]]), fill_value=0).values  # cols 00,01,10,11


def cell_probs(se1, sp1, se2, sp2, pi, cp=0.0, cn=0.0):
    pos = np.array([(1 - se1) * (1 - se2) + cp, (1 - se1) * se2 - cp, se1 * (1 - se2) - cp, se1 * se2 + cp])
    neg = np.array([sp1 * sp2 + cn, sp1 * (1 - sp2) - cn, (1 - sp1) * sp2 - cn, (1 - sp1) * (1 - sp2) + cn])
    return pi[:, None] * pos[None, :] + (1 - pi[:, None]) * neg[None, :]


def nll(th, C, mode):
    k = C.shape[0]
    if mode == "free_se":                        # sensitivities free by population
        se1 = expit(th[0:k]); se2 = expit(th[k:2 * k]); sp1, sp2 = expit(th[2 * k]), expit(th[2 * k + 1]); pi = expit(th[2 * k + 2:])
        P = np.vstack([cell_probs(se1[j], sp1, se2[j], sp2, pi[j:j + 1]) for j in range(k)])
    else:
        se1, sp1, se2, sp2 = expit(th[:4]); pi = expit(th[4:4 + k]); cp = 0.0
        if mode == "dep":
            lo, hi = max(-(1 - se1) * (1 - se2), -se1 * se2), min((1 - se1) * se2, se1 * (1 - se2))
            cp = lo + (hi - lo) * expit(th[4 + k])
        P = cell_probs(se1, sp1, se2, sp2, pi, cp)
    return -(C * np.log(np.clip(P, 1e-300, None))).sum()


def npar(k, mode): return {"base": 4 + k, "dep": 5 + k, "free_se": 2 * k + 2 + k}[mode]


def fit(C, mode="base", starts=20, seed=0, x0=None):
    rng = np.random.default_rng(seed); best = None; k = C.shape[0]; n = npar(k, mode)
    for s in range(starts):
        th = x0 if (x0 is not None and s == 0) else rng.normal(0, 1, n) + np.r_[
            ([1.5, 3.5, 0.5, 4.0] if mode != "free_se" else [1.5] * k + [0.5] * k + [3.5, 4.0]), [-1] * k, [0] * (mode == "dep")]
        r = minimize(nll, th, args=(C, mode), method="BFGS")
        if mode != "free_se":
            se1, sp1, se2, sp2 = expit(r.x[:4])
            if se1 + sp1 < 1: continue                   # label switching: keep the 'dyskinesia = positive' labelling
        if best is None or r.fun < best.fun: best = r
    return best


def sat_nll(C):
    return -(C * np.log(np.clip(C / C.sum(1, keepdims=True), 1e-300, None))).sum()


def report(name, pop, mode="base", boot=500):
    C = counts(v, pop); k = C.shape[0]; r = fit(C, mode)
    df_ = 3 * k - npar(k, mode); G2 = 2 * (r.fun - sat_nll(C))
    est = expit(r.x[:4]) if mode != "free_se" else None
    line = "%-38s pops=%d  G2=%.2f on %d df%s" % (name, k, G2, df_, ("  p=%.3f" % chi2.sf(G2, df_)) if df_ > 0 else "")
    if mode == "free_se":
        se1 = expit(r.x[:k]); se2 = expit(r.x[k:2 * k]); sp1, sp2 = expit(r.x[2 * k:2 * k + 2])
        print(line); print("    report sensitivity by population:", np.round(se1, 3), "| examiner sensitivity:", np.round(se2, 3),
                           "| report false-pos %.3f, examiner false-pos %.3f" % (1 - sp1, 1 - sp2)); return None
    ids = v.PATNO.unique(); rng = np.random.default_rng(1); B = []
    grp = {p: g for p, g in v.groupby("PATNO")}
    for _ in range(boot):
        s = rng.choice(ids, len(ids)); vb = pd.concat([grp[p] for p in s])
        rb = fit(counts(vb, pop), mode, starts=1, x0=r.x); B.append(expit(rb.x[:4]))
    B = np.array(B); lo, hi = np.percentile(B, 2.5, 0), np.percentile(B, 97.5, 0)
    vals = [est[0], 1 - est[1], est[2], 1 - est[3]]; L = [lo[0], 1 - hi[1], lo[2], 1 - hi[3]]; U = [hi[0], 1 - lo[1], hi[2], 1 - lo[3]]
    print(line + "\n    report detects %.3f (%.3f, %.3f) | report false %.3f (%.3f, %.3f) | examiner detects %.3f (%.3f, %.3f) | examiner false %.3f (%.3f, %.3f)"
          % tuple(np.ravel(list(zip(vals, L, U)))) + ("  | prevalence by population: " + ", ".join("%.3f" % x for x in expit(r.x[4:4 + k]))), flush=True)
    return dict(analysis=name, populations=k, G2=G2, df=df_, report_detects=vals[0], rd_lo=L[0], rd_hi=U[0], report_false=vals[1], rf_lo=L[1], rf_hi=U[1],
                examiner_detects=vals[2], ed_lo=L[2], ed_hi=U[2], examiner_false=vals[3], ef_lo=L[3], ef_hi=U[3])


if __name__ == "__main__":
    print("visits %d, patients %d" % (len(v), v.PATNO.nunique()))
    print(pd.crosstab([v.band], [v.t1, v.t2]))
    rows = [report("PRIMARY: time-since-levodopa bands", "band"),
            report("sex", "female"), report("enrolment era", "era")]
    v["band_sex"] = v.band * 2 + v.female
    rows.append(report("band x sex", "band_sex"))
    rows.append(report("bands + conditional dependence", "band", mode="dep", boot=200))
    report("bands, sensitivities free by band", "band", mode="free_se")
    pd.DataFrame([r for r in rows if r]).to_csv("hui_walter_results.csv", index=False)

    # what the HMMs imply for the same visit-level quantities
    X = H.pack(H.v); rng = np.random.default_rng(7)
    b3, _ = H.fit(X, 3, False, starts=4, seed=30); pr = H.unpack(b3.x, 3, False)
    acc = {b: [] for b in range(3)}
    for _ in range(100):
        S, Y1, Y2 = H.simulate(pr, X, rng); band = np.digitize(np.nan_to_num(X["T"]), [2, 5]); ok = X["M"] & ~np.isnan(X["Y2"])
        for b in range(3):
            m = ok & (band == b); dz = S > 0
            acc[b].append([np.mean(Y1[m & dz] > 0), np.mean(Y1[m & ~dz] > 0), np.mean(Y2[m & dz] == 1), np.mean(Y2[m & ~dz] == 1), np.mean(dz[m])])
    print("\nThree-state HMM, implied visit-level rates for 'any dyskinesia' (early or established):")
    for b, lab in enumerate(["0-2y", "2-5y", "5y+"]):
        a = np.mean(acc[b], 0); print("  %-5s report detects %.3f | report false %.3f | examiner detects %.3f | examiner false %.3f | prevalence %.3f" % (lab, *a))
