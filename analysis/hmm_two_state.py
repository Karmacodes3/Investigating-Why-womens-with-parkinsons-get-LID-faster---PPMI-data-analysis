"""
LATENT-STATE MODEL OF DYSKINESIA -- FEASIBILITY CHECK   (plan fixed 17 Nov 2026)

Two-state continuous-time hidden Markov model, panel data.
  true state      1 = no dyskinesia, 2 = dyskinesia; everyone starts in state 1 at
                  levodopa start
  transitions     onset rate q12 piecewise constant on 0-2, 2-5, 5+ years since
                  levodopa; remission rate q21 constant
  two indicators  y1 = patient report (Part IV 4.1 or 4.2 > 0)
                  y2 = examiner saw dyskinesia at the same visit (DYSKPRES)
                  each with its own detection probability in state 2 (se) and
                  false-positive probability in state 1 (fp); errors assumed
                  independent given the true state
Feasibility questions, fixed in advance:
  1. Do 30 random starts reach the same optimum (identifiability)?
  2. Are bootstrap intervals for the error rates usefully narrow?
  3. Does the model reproduce statistics it was not fitted to?
  4. Do the answers survive (a) dropping the examiner indicator, (b) splitting by
     enrolment era, (c) a stricter patient-report definition (4.1 > 0 only)?
  5. Likelihood-ratio tests: is true remission needed (q21 = 0)? are false
     patient reports needed (fp1 = 0)?
"""
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scipy.optimize import minimize
from scipy.stats import chi2
warnings.filterwarnings("ignore")
BANDS = [0.0, 2.0, 5.0, np.inf]

data, blocks, bench = P.load_ppmi(verbose=False)
p4, p3 = P._read("MDS-UPDRS_Part_IV"), P._read("MDS-UPDRS_Part_III")
ls = data.ls.dropna()
for c in ["NP4WDYSK", "NP4DYSKI"]:
    p4[c] = pd.to_numeric(p4[c], errors="coerce"); p4.loc[p4[c] > 4, c] = np.nan
p4["dt"] = P._dt(p4.INFODT)
v = p4[p4.PATNO.isin(ls.index) & p4.dt.notna() & p4[["NP4WDYSK", "NP4DYSKI"]].notna().any(axis=1)].copy()
v["t"] = (v.dt - v.PATNO.map(ls)).dt.days / 365.25
v = v[v.t > 0]
v["y1"] = ((v.NP4WDYSK.fillna(0) > 0) | (v.NP4DYSKI.fillna(0) > 0)).astype(float)
v["y1s"] = (v.NP4WDYSK.fillna(0) > 0).astype(float)
v = v.groupby(["PATNO", "dt"], as_index=False).agg(t=("t", "first"), y1=("y1", "max"), y1s=("y1s", "max"))
p3["dy"] = pd.to_numeric(p3.DYSKPRES, errors="coerce"); p3["dt"] = P._dt(p3.INFODT)
ex = p3[p3.dy.isin([0, 1])].groupby(["PATNO", "dt"]).dy.max().rename("y2").reset_index()
v = v.merge(ex, on=["PATNO", "dt"], how="left").sort_values(["PATNO", "t"])
v["era"] = np.where(P._dt(data.ENROLL_DATE).dt.year.reindex(v.PATNO).values <= 2015, 0, 1)


def pack(df, ycol="y1", use_y2=True):
    ids = df.PATNO.unique(); n = len(ids); L = df.groupby("PATNO").size().max()
    T = np.full((n, L), np.nan); Y1 = np.full((n, L), np.nan); Y2 = np.full((n, L), np.nan)
    for k, (_, g) in enumerate(df.groupby("PATNO", sort=False)):
        m = len(g); T[k, :m] = g.t.values; Y1[k, :m] = g[ycol].values
        if use_y2: Y2[k, :m] = g.y2.values
    prev = np.concatenate([np.zeros((n, 1)), T[:, :-1]], axis=1)
    D = np.stack([np.clip(np.minimum(T, BANDS[b + 1]) - np.maximum(prev, BANDS[b]), 0, None) for b in range(3)], axis=2)
    return dict(T=T, Y1=Y1, Y2=Y2, D=np.nan_to_num(D), M=~np.isnan(T), n=n, L=L)


def trans(a, b, d):
    s = a + b; e = np.exp(-s * d)
    Pm = np.empty(d.shape + (2, 2))
    Pm[..., 0, 0] = (b + a * e) / s; Pm[..., 0, 1] = a * (1 - e) / s
    Pm[..., 1, 0] = b * (1 - e) / s; Pm[..., 1, 1] = (a + b * e) / s
    return Pm


def unpack(th, fix):
    q12 = np.exp(th[0:3]); q21 = 0.0 if fix.get("q21") == 0 else np.exp(th[3])
    sg = lambda x: 1 / (1 + np.exp(-x))
    se1, fp1, se2, fp2 = sg(th[4]), sg(th[5]), sg(th[6]), sg(th[7])
    if fix.get("fp1") == 0: fp1 = 0.0
    if fix.get("perfect1"): se1, fp1 = 1.0, 0.0
    return q12, q21, se1, fp1, se2, fp2


def negll(th, X, fix={}, w=None):
    q12, q21, se1, fp1, se2, fp2 = unpack(th, fix)
    al = np.zeros((X["n"], 2)); al[:, 0] = 1.0; ll = np.zeros(X["n"])
    eps = 1e-300
    for l in range(X["L"]):
        m = X["M"][:, l]
        if not m.any(): break
        Pm = trans(q12[0], q21, X["D"][:, l, 0])
        for b in (1, 2):
            Pm = np.einsum("nij,njk->nik", Pm, trans(q12[b], q21, X["D"][:, l, b]))
        a2 = np.einsum("ni,nij->nj", al, Pm)
        y1, y2 = X["Y1"][:, l], X["Y2"][:, l]
        e1 = np.where(y1 == 1, fp1, 1 - fp1); e2 = np.where(y1 == 1, se1, 1 - se1)
        o = ~np.isnan(y2)
        e1 = e1 * np.where(o, np.where(y2 == 1, fp2, 1 - fp2), 1.0); e2 = e2 * np.where(o, np.where(y2 == 1, se2, 1 - se2), 1.0)
        a2 = a2 * np.stack([e1, e2], 1); c = a2.sum(1)
        al = np.where(m[:, None], a2 / np.maximum(c, eps)[:, None], al)
        ll += np.where(m, np.log(np.maximum(c, eps)), 0.0)
    return -(ll if w is None else ll * w).sum()


def fit(X, fix={}, starts=1, seed=0, x0=None, w=None):
    rng = np.random.default_rng(seed); best = None; vals = []
    for s in range(starts):
        th0 = x0 if (x0 is not None and s == 0) else np.concatenate([np.log(rng.uniform(.02, .3, 3)), [np.log(rng.uniform(.02, .6))],
                                                                    rng.normal([1.5, -3, 0, -4], 1.0)])
        r = minimize(negll, th0, args=(X, fix, w), method="L-BFGS-B", bounds=[(-9, 3)] * 4 + [(-9, 9)] * 4)
        vals.append((r.fun, unpack(r.x, fix)))
        if best is None or r.fun < best.fun: best = r
    return best, vals


def simulate(par, X, rng):
    """true states and both indicators on the real visit schedule"""
    q12, q21, se1, fp1, se2, fp2 = par
    n, L = X["n"], X["L"]; S = np.zeros((n, L), int); st = np.zeros(n, int)
    for l in range(L):
        Pm = trans(q12[0], max(q21, 1e-12), X["D"][:, l, 0])
        for b in (1, 2):
            Pm = np.einsum("nij,njk->nik", Pm, trans(q12[b], max(q21, 1e-12), X["D"][:, l, b]))
        p2 = Pm[np.arange(n), st, 1]; st = (rng.random(n) < p2).astype(int); S[:, l] = st
    Y1 = np.where(S == 1, rng.random((n, L)) < se1, rng.random((n, L)) < fp1).astype(float)
    Y2 = np.where(S == 1, rng.random((n, L)) < se2, rng.random((n, L)) < fp2).astype(float)
    Y1[~X["M"]] = np.nan; Y2[~X["M"] | np.isnan(X["Y2"])] = np.nan
    return S, Y1, Y2


def summary_stats(Y1, Y2, M, T):
    ever = first_n = first_rev = npos = rev = 0
    for k in range(len(Y1)):
        s = Y1[k, M[k]] == 1; i = np.where(s)[0]
        if len(i):
            ever += 1
            if i[0] < len(s) - 1: first_n += 1; first_rev += (not s[i[0] + 1])
        npos += s[:-1].sum(); rev += (s[:-1] & ~s[1:]).sum()
    o = M & ~np.isnan(Y2)
    out = dict(ever_positive=ever / len(Y1), first_positive_reverts=first_rev / max(first_n, 1), any_positive_reverts=rev / max(npos, 1),
               examiner_pos_given_report_pos=np.mean(Y2[o & (Y1 == 1)]), examiner_pos_given_report_neg=np.mean(Y2[o & (Y1 == 0)]))
    for a, b in [(0, 2), (2, 5), (5, 99)]:
        mm = M & (T > a) & (T <= b); out["report_pos_%d_%dy" % (a, b)] = np.mean(Y1[mm])
    return out


def show(par):
    q12, q21, se1, fp1, se2, fp2 = par
    return ("onset/yr %.3f, %.3f, %.3f | remission/yr %.3f | patient report: detects %.3f, false %.3f | examiner: detects %.3f, false %.3f"
            % (*q12, q21, se1, fp1, se2, fp2))


if __name__ == "__main__":
    X = pack(v)
    o = v.y2.notna()
    print("patients %d, visits %d, visits with an examiner rating %d" % (X["n"], len(v), o.sum()))
    print("visit-level cross-tab, patient report (rows) x examiner (cols):\n", pd.crosstab(v.y1[o], v.y2[o]))

    print("\n1. IDENTIFIABILITY: 30 random starts, two-indicator model")
    best, vals = fit(X, starts=30)
    f = np.array([x[0] for x in vals]); near = f < f.min() + 0.5
    print("   starts within 0.5 log-likelihood units of the best: %d of 30" % near.sum())
    P_ = np.array([[*x[1][0], *x[1][1:]] for x, k in zip(vals, near) if k])
    print("   range of estimates among those starts (min-max):", np.round(P_.min(0), 3), np.round(P_.max(0), 3))
    par = unpack(best.x, {}); print("   MLE:", show(par), "| -logL %.1f" % best.fun)

    print("\n5. LIKELIHOOD-RATIO TESTS")
    for label, fix in [("no true remission (q21 = 0)", {"q21": 0}), ("no false patient reports (fp1 = 0)", {"fp1": 0})]:
        r0, _ = fit(X, fix=fix, starts=10)
        lr = 2 * (r0.fun - best.fun); print("   %-36s LR = %.1f, p = %.2g | %s" % (label, lr, chi2.sf(lr, 1) / 2, show(unpack(r0.x, fix))))

    print("\n2. BOOTSTRAP (200 resamples of patients)")
    rng = np.random.default_rng(42); B = []
    for b in range(200):
        w = np.bincount(rng.integers(0, X["n"], X["n"]), minlength=X["n"]).astype(float)
        rb, _ = fit(X, x0=best.x, w=w); pb = unpack(rb.x, {}); B.append([*pb[0], *pb[1:]])
    B = np.array(B); est = np.array([*par[0], *par[1:]])
    names = ["onset rate 0-2y", "onset rate 2-5y", "onset rate 5y+", "remission rate", "patient report detects", "patient report false",
             "examiner detects", "examiner false"]
    tab = pd.DataFrame(dict(parameter=names, estimate=est, lo=np.percentile(B, 2.5, 0), hi=np.percentile(B, 97.5, 0)))
    tab.loc[len(tab)] = ["mean time in dyskinesia before remission (y)", 1 / est[3], *np.percentile(1 / B[:, 3], [2.5, 97.5])]
    print(tab.round(3).to_string(index=False)); tab.to_csv("hmm_estimates.csv", index=False)

    print("\n3. DOES THE MODEL REPRODUCE THE DATA? (observed vs mean of 200 simulations)")
    obs = summary_stats(X["Y1"], X["Y2"], X["M"], X["T"]); sims = []; attr = []
    for _ in range(200):
        S, Y1, Y2 = simulate(par, X, rng); sims.append(summary_stats(Y1, Y2, X["M"], X["T"]))
        tr = err_fp = err_fn = tot = 0
        for k in range(X["n"]):
            m = X["M"][k]; s = Y1[k, m] == 1; i = np.where(s)[0]
            if len(i) and i[0] < len(s) - 1 and not s[i[0] + 1]:
                tot += 1; a, c = S[k, i[0]], S[k, i[0] + 1]
                if a == 0: err_fp += 1
                elif c == 1: err_fn += 1
                else: tr += 1
        attr.append([err_fp / tot, err_fn / tot, tr / tot])
    sm = pd.DataFrame(sims)
    chk = pd.DataFrame(dict(observed=pd.Series(obs), simulated=sm.mean(), sim_lo=sm.quantile(.025), sim_hi=sm.quantile(.975)))
    print(chk.round(3).to_string()); chk.to_csv("hmm_fit_check.csv")
    a = np.mean(attr, 0)
    print("\n   Under the fitted model, a first positive that reverts is: a false report %.0f%% | a missed report at the next visit %.0f%% | a true remission %.0f%%" % tuple(100 * a))

    print("\n4. SENSITIVITY")
    r1, _ = fit(pack(v, use_y2=False), starts=20); print("   (a) patient report only  :", show(unpack(r1.x, {})))
    for e_, lab in [(0, "enrolled 2010-2015"), (1, "enrolled 2016+     ")]:
        Xe = pack(v[v.era == e_]); re, _ = fit(Xe, starts=10); print("   (b) %s (n=%d):" % (lab, Xe["n"]), show(unpack(re.x, {})))
    r2, _ = fit(pack(v, ycol="y1s"), starts=10); print("   (c) report = item 4.1 > 0 :", show(unpack(r2.x, {})))
