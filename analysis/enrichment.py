"""
ENRICHMENT ANALYSIS FOR A DYSKINESIA-PREVENTION TRIAL   (plan fixed 20 Nov 2026, before running)

Risk model   the 6-variable clinical benchmark (ridge Cox, penalty by nested CV).
             Every patient gets an OUT-OF-FOLD risk (5 outer folds x 5 seeds; absolute
             3-year risk from the training-fold baseline hazard, averaged over seeds),
             so no patient is scored by a model that saw them.
Endpoints    any dyskinesia (Part IV 4.1 or 4.2 > 0; primary)
             sustained dyskinesia (positive at two consecutive visits)
Performance  C-index; calibration of predicted vs Kaplan-Meier 3-year risk by fifths;
             calibration slope (Cox regression of the outcome on the out-of-fold linear predictor)
Enrichment   recruit everyone, or only the top 2/3, 1/2, 1/3 of predicted risk; or by a
             simple rule (age < 65; age < 55). 3-year Kaplan-Meier risk in each group.
Trial size   1:1 two-arm trial, fixed 3-year follow-up, log-rank, two-sided alpha 0.05,
             power 0.80, target hazard ratio 0.60 (sensitivity 0.70).
             Events needed d = 4 (z_.975 + z_.80)^2 / (log HR)^2  (Schoenfeld)
             Patients N = d / mean(p_control, 1 - (1 - p_control)^HR)
             Screened  = N / share of patients eligible under the selection rule
Intervals    1000 bootstrap resamples of patients (risk scores held fixed; cut-points re-drawn)
Ignored      death and dropout before 3 years (would raise all trial sizes in proportion)
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P, outcome_definitions as A
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv
from lifelines import KaplanMeierFitter, CoxPHFitter
from scipy.stats import norm

data, blocks, bench = P.load_ppmi(verbose=False)
D = data[data[bench].notna().all(axis=1)].join(A.O[["time_sustained", "ev_sustained"]])
H3 = 3.0


def oof_risk(d, tcol, ecol, seeds=5):
    X = d[bench].values.astype(float); e = d[ecol].astype(bool).values; t = d[tcol].values
    LP = np.zeros((seeds, len(d))); R3 = np.zeros((seeds, len(d)))
    for s in range(seeds):
        fold = np.random.default_rng(s).permutation(len(d)) % 5
        for k in range(5):
            tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
            # inner CV for the ridge penalty
            ifold = np.random.default_rng(s + 1 + k).permutation(len(tr)) % 3; best = (-1, None)
            for a in P.RIDGE_ALPHAS:
                sc = []
                for j in range(3):
                    itr, ite = tr[ifold != j], tr[ifold == j]
                    imp = SimpleImputer(strategy="median").fit(X[itr]); sca = StandardScaler().fit(imp.transform(X[itr]))
                    m = CoxPHSurvivalAnalysis(alpha=a).fit(sca.transform(imp.transform(X[itr])), Surv.from_arrays(e[itr], t[itr]))
                    sc.append(P._cidx(e[ite], t[ite], m.predict(sca.transform(imp.transform(X[ite])))))
                if np.mean(sc) > best[0]: best = (np.mean(sc), a)
            imp = SimpleImputer(strategy="median").fit(X[tr]); sca = StandardScaler().fit(imp.transform(X[tr]))
            m = CoxPHSurvivalAnalysis(alpha=best[1]).fit(sca.transform(imp.transform(X[tr])), Surv.from_arrays(e[tr], t[tr]))
            Z = sca.transform(imp.transform(X[te])); LP[s, te] = m.predict(Z)
            R3[s, te] = 1 - np.array([f(min(H3, f.x[-1])) for f in m.predict_survival_function(Z)])
    return LP.mean(0), R3.mean(0)


def km3(t, e):
    k = KaplanMeierFitter().fit(t, e); return 1 - float(k.predict(H3))


def trial_n(p, hr=0.60, alpha=0.05, power=0.80):
    d = 4 * (norm.ppf(1 - alpha / 2) + norm.ppf(power)) ** 2 / np.log(hr) ** 2
    return d / ((p + 1 - (1 - p) ** hr) / 2), d


def selections(d, lp):
    q = lambda f: lp >= np.quantile(lp, 1 - f)
    return {"all-comers": np.ones(len(d), bool), "top 2/3 of predicted risk": q(2 / 3), "top 1/2": q(1 / 2), "top 1/3": q(1 / 3),
            "rule: age < 65": (d.age < 65).values, "rule: age < 55": (d.age < 55).values}


def run(tcol, ecol, label):
    d = D.dropna(subset=[tcol, ecol]); d = d[d[tcol] > 0].copy()
    lp, r3 = oof_risk(d, tcol, ecol)
    t, e = d[tcol].values, d[ecol].astype(bool).values
    print("\n" + "=" * 112 + "\n%s | n=%d, events=%d, 3-year Kaplan-Meier risk %.3f" % (label, len(d), e.sum(), km3(t, e)))
    c = P._cidx(e, t, lp)
    cf = CoxPHFitter().fit(pd.DataFrame(dict(t=t, e=e, lp=(lp - lp.mean()))), "t", "e"); sl = cf.summary.loc["lp"]
    print("out-of-fold C-index %.3f | calibration slope %.2f (%.2f, %.2f)  [1 = ideal; < 1 = predictions too extreme]"
          % (c, sl["coef"], sl["coef lower 95%"], sl["coef upper 95%"]))
    print("calibration by fifths of predicted 3-year risk:")
    fifth = pd.qcut(r3, 5, labels=False)
    cal = []
    for g in range(5):
        m = fifth == g; cal.append(dict(fifth=g + 1, n=int(m.sum()), predicted=r3[m].mean(), observed=km3(t[m], e[m])))
    cal = pd.DataFrame(cal); print(cal.round(3).to_string(index=False))
    S = selections(d, lp); rows = []
    rng = np.random.default_rng(42); boot = {k: [] for k in S}
    for _ in range(1000):
        i = rng.integers(0, len(d), len(d)); db = d.iloc[i]; Sb = selections(db, lp[i])
        for k, m in Sb.items():
            p = km3(t[i][m], e[i][m]); boot[k].append([p, trial_n(p)[0], trial_n(p)[0] / m.mean()])
    for k, m in S.items():
        p = km3(t[m], e[m]); n6, ev = trial_n(p); n7, _ = trial_n(p, hr=0.70); b = np.array(boot[k])
        rows.append(dict(endpoint=label, selection=k, share_eligible=m.mean(), n=int(m.sum()), risk3=p, risk_lo=np.percentile(b[:, 0], 2.5), risk_hi=np.percentile(b[:, 0], 97.5),
                         N_hr060=n6, N_lo=np.percentile(b[:, 1], 2.5), N_hi=np.percentile(b[:, 1], 97.5), screened_hr060=n6 / m.mean(),
                         scr_lo=np.percentile(b[:, 2], 2.5), scr_hi=np.percentile(b[:, 2], 97.5), N_hr070=n7, events_needed_hr060=ev))
    T = pd.DataFrame(rows); base = T.N_hr060.iloc[0]; T["N_vs_all"] = T.N_hr060 / base
    pd.set_option("display.width", 250)
    print("\nENRICHMENT (target HR 0.60, 3-year follow-up, 80%% power; events needed %.0f)" % ev)
    for _, r in T.iterrows():
        print("  %-27s eligible %3.0f%% | 3y risk %.2f (%.2f, %.2f) | trial N %4.0f (%4.0f, %4.0f) = %3.0f%% of all-comers | screened %5.0f (%5.0f, %5.0f) | N at HR 0.70: %4.0f"
              % (r.selection, 100 * r.share_eligible, r.risk3, r.risk_lo, r.risk_hi, r.N_hr060, r.N_lo, r.N_hi, 100 * r.N_vs_all, r.screened_hr060, r.scr_lo, r.scr_hi, r.N_hr070))
    return T, cal.assign(endpoint=label), pd.DataFrame(dict(PATNO=d.index, lp=lp, risk3=r3, endpoint=label))


if __name__ == "__main__":
    out = [run("time_dysk", "ev_dysk", "any dyskinesia"), run("time_sustained", "ev_sustained", "sustained dyskinesia")]
    pd.concat([o[0] for o in out]).to_csv("enrichment_trial_sizes.csv", index=False)
    pd.concat([o[1] for o in out]).to_csv("enrichment_calibration.csv", index=False)
    pd.concat([o[2] for o in out]).to_csv("enrichment_oof_risk.csv", index=False)
