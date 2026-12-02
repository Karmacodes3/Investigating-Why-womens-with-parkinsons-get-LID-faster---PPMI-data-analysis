"""
SEX DIFFERENCES IN THE THREE-STATE MODEL   (plan fixed 17 Nov 2026, before fitting)

Question: is the known sex difference in dyskinesia a difference in the DISEASE
(onset, progression, remission) or in the MEASUREMENT (how readily it is reported
or observed)?

Same three-state model (none / early / established; three-level patient report;
examiner item). Nested models, compared by likelihood-ratio test:
  pooled        men and women share every parameter                          (15)
  onset         + one female rate ratio on onset                             (16)
  transitions   all six transition rates free by sex, emissions shared       (21)
  emissions     all nine emission parameters free by sex, transitions shared (24)
  emis+onset    emissions free by sex + female rate ratio on onset           (25)
  all           everything free by sex (= separate fits)                     (30)
Intervals: 100 bootstrap resamples within sex for the fully separate fits.
Not adjusted for age, weight or dose. Exploratory. Note: an earlier two-state
analysis of sex on onset vs remission was withdrawn because it treated every
score change as a real transition; this model allows changes to be error.
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hmm_three_state as H
from scipy.optimize import minimize
from scipy.stats import chi2

v = H.v.copy(); v["female"] = H.data.female.reindex(v.PATNO).values
v = v[v.female.notna()]
Xm, Xf, Xall = H.pack(v[v.female == 0]), H.pack(v[v.female == 1]), H.pack(v)
TR, EM = list(range(6)), list(range(6, 15))
MODELS = {"pooled": [], "onset": "onset", "transitions": TR, "emissions": EM, "emis+onset": "emis+onset", "all": TR + EM}


def split(th, free):
    tm = th[:15].copy(); tf = th[:15].copy(); d = th[15:]
    if isinstance(free, str):
        if free == "onset": tf[0:3] += d[0]
        else: tf[EM] += d[:9]; tf[0:3] += d[9]
    else: tf[free] += d
    return tm, tf


def nll(th, free, wm=None, wf=None):
    tm, tf = split(th, free)
    return H.negll(tm, Xm, 3, False, wm) + H.negll(tf, Xf, 3, False, wf)


def nd(free): return 1 if free == "onset" else (10 if free == "emis+onset" else len(free))


def fit(free, x0, starts=6, seed=0, wm=None, wf=None):
    rng = np.random.default_rng(seed); best = None
    k = nd(free); bounds = [(-9, 3)] * 6 + [(-9, 9)] * 9 + [(-4, 4)] * k
    for s in range(starts):
        th0 = np.concatenate([x0[:15] + (rng.normal(0, .3, 15) if s else 0), (rng.normal(0, .3, k) if s else np.zeros(k))])
        r = minimize(nll, th0, args=(free, wm, wf), method="L-BFGS-B", bounds=bounds, options=dict(maxiter=500))
        if best is None or r.fun < best.fun: best = r
    return best


def vec(th):
    p = H.unpack(th, 3, False)
    return np.array([*p["q12"], p["q21"], p["q23"], p["q32"], 1 - p["E1"][0, 0], 1 - p["E1"][1, 0], 1 - p["E1"][2, 0],
                     p["E1"][1, 2], p["E1"][2, 2], *p["E2"]])
NAMES = ["onset rate 0-2y", "onset rate 2-5y", "onset rate 5y+", "early -> none (remission)", "early -> established", "established -> early",
         "report positive | none", "report positive | early", "report positive | established", "report high | early", "report high | established",
         "examiner positive | none", "examiner positive | early", "examiner positive | established"]

if __name__ == "__main__":
    print("men: %d patients, %d visits | women: %d patients, %d visits" % (Xm["n"], Xm["M"].sum(), Xf["n"], Xf["M"].sum()))
    for lab, X in [("men", Xm), ("women", Xf)]:
        s, _ = H.stats(X["Y1"], X["Y2"], X)
        print("  observed %-5s ever positive %.3f | first report reverts %.3f | examiner positive given report positive %.3f"
              % (lab, s["ever_positive"], s["first_positive_reverts"], s["examiner_pos_given_report_pos"]))
    b0, _ = H.fit(Xall, 3, False, starts=8, seed=30)
    F = {}
    for name, free in MODELS.items():
        F[name] = fit(free, b0.x, starts=1 if name == "pooled" else 6, seed=len(name))
        k = 15 + nd(free)
        print("%-12s -logL %.2f  params %d  AIC %.1f  BIC %.1f" % (name, F[name].fun, k, 2 * F[name].fun + 2 * k, 2 * F[name].fun + k * np.log(Xall["n"])), flush=True)

    def lrt(big, small, df, label):
        lr = 2 * (F[small].fun - F[big].fun); print("  %-62s LR %.2f on %d df, p = %.3g" % (label, lr, df, chi2.sf(lr, df)))
    print("\nLIKELIHOOD-RATIO TESTS")
    lrt("all", "pooled", 15, "any sex difference at all")
    lrt("onset", "pooled", 1, "onset rate differs by sex (shared measurement)")
    lrt("transitions", "onset", 5, "other transitions differ beyond onset")
    lrt("emissions", "pooled", 9, "measurement differs by sex (shared transitions)")
    lrt("emis+onset", "emissions", 1, "onset differs by sex AFTER allowing measurement to differ")
    lrt("all", "emissions", 6, "transitions differ after allowing measurement to differ")
    lrt("all", "transitions", 9, "measurement differs after allowing transitions to differ")
    print("\nfemale onset rate ratio, shared measurement: %.2f | allowing sex-specific measurement: %.2f"
          % (np.exp(F["onset"].x[15]), np.exp(F["emis+onset"].x[24])))

    # separate fits + bootstrap within sex
    tm, tf = split(F["all"].x, TR + EM); rng = np.random.default_rng(42); Bm, Bf, Br = [], [], []
    for i in range(100):
        wm = np.bincount(rng.integers(0, Xm["n"], Xm["n"]), minlength=Xm["n"]).astype(float)
        wf = np.bincount(rng.integers(0, Xf["n"], Xf["n"]), minlength=Xf["n"]).astype(float)
        rm, _ = H.fit(Xm, 3, False, x0=tm, w=wm); rf, _ = H.fit(Xf, 3, False, x0=tf, w=wf)
        Bm.append(vec(rm.x)); Bf.append(vec(rf.x))
        if i % 25 == 24: print("boot", i + 1, flush=True)
    Bm, Bf = np.array(Bm), np.array(Bf); em, ef = vec(tm), vec(tf)
    fmt = lambda e, B: ["%.3f (%.3f, %.3f)" % (a, l, h) for a, l, h in zip(e, np.percentile(B, 2.5, 0), np.percentile(B, 97.5, 0))]
    ratio = Bf / np.maximum(Bm, 1e-9)
    T = pd.DataFrame(dict(parameter=NAMES, men=fmt(em, Bm), women=fmt(ef, Bf),
                          women_over_men=["%.2f (%.2f, %.2f)" % (a, l, h) for a, l, h in zip(ef / np.maximum(em, 1e-9), np.percentile(ratio, 2.5, 0), np.percentile(ratio, 97.5, 0))]))
    pd.set_option("display.width", 220); print("\nSEPARATE FITS BY SEX (95% bootstrap intervals)"); print(T.to_string(index=False)); T.to_csv("hmm_sex_estimates.csv", index=False)
