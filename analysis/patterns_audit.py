"""Post hoc audit of the CONFIRMED rules (not pre-specified):
 1. informative beyond the six clinical variables? logistic regression on all eligible patients
 2. SAA rules: confounded by assay run date / enrolment era?
 3. why did 'LD mg/kg high' fail to replicate?"""
import os, sys, numpy as np, pandas as pd, statsmodels.api as sm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
T = pd.read_pickle("pattern_items.pkl"); RAW = pd.read_pickle("pattern_raw.pkl"); R = pd.read_csv("pattern_rules.csv")
data, blocks, bench = P.load_ppmi(verbose=False)
Xc = data.loc[T.index, bench].copy(); Xc = (Xc - Xc.mean()) / Xc.std(); Xc["female"] = data.loc[T.index, "female"]
saa = P._read("SAA_Biospecimen_Analysis_Results")
s = saa[(saa.COHORT == "PD") & saa.CLINICAL_EVENT.isin(["BL", "SC"]) & saa.Fmax_24h_Rep1.notna()].drop_duplicates("PATNO").set_index("PATNO")
run_year = pd.to_datetime(s.RUNDATE, errors="coerce").dt.year.reindex(T.index)
enroll_year = P._dt(data.ENROLL_DATE).dt.year.reindex(T.index)
print("SAA 24h run years:", run_year.value_counts().sort_index().to_dict())
C = R[R.confirmed == True]
for _, r in C.iterrows():
    items = r.rule.split(" & "); y = T[r.outcome]
    ok = y.notna() & pd.concat([T[i].notna() for i in items], axis=1).all(axis=1)
    ind = pd.concat([T[i].fillna(False).astype(bool) for i in items], axis=1).all(axis=1).astype(float)
    Z = Xc[ok].copy(); Z["rule"] = ind[ok]
    if any(i in ("female", "male") for i in items): Z = Z.drop(columns=["female"])   # sex rule: cannot adjust for sex itself
    drop = [b for b in bench if any(b in i or (b == "female" and i in ("female", "male")) for i in [])]
    m = sm.Logit(y[ok], sm.add_constant(Z)).fit(disp=0, method="bfgs", maxiter=500)
    or_, lo, hi = np.exp(m.params["rule"]), *np.exp(m.conf_int().loc["rule"])
    m0 = sm.Logit(y[ok], sm.add_constant(ind[ok])).fit(disp=0)
    line = "%-20s %-44s n=%3d | crude OR %.2f | adjusted for 6 clinical vars OR %.2f (%.2f, %.2f) p=%.3f" % (
        r.outcome[:20], r.rule[:44], ok.sum(), np.exp(m0.params.iloc[1]), or_, lo, hi, m.pvalues["rule"])
    if "SAA" in r.rule:
        Z2 = Z.copy(); Z2["run_year"] = run_year[ok]; Z2["enroll_year"] = enroll_year[ok]; Z2 = Z2.dropna()
        m2 = sm.Logit(y[Z2.index], sm.add_constant(Z2)).fit(disp=0)
        line += " | + run & enrolment year OR %.2f (%.2f, %.2f) p=%.3f" % (np.exp(m2.params["rule"]), *np.exp(m2.conf_int().loc["rule"]), m2.pvalues["rule"])
        ttl = T["SAA time-to-threshold low"]
        line += " | TTT-low share by run year: " + str(pd.crosstab(run_year[ttl.notna()], ttl[ttl.notna()], normalize="index")[True].round(2).to_dict())
    print(line)
print("\n'LD mg/kg high' and dyskinesia by 3y, by half (rate with / without):")
for h in ["discovery", "validation"]:
    m = (T.half == h) & T["dyskinesia by 3y"].notna() & T["LD mg/kg high"].notna(); y = T["dyskinesia by 3y"][m]; x = T["LD mg/kg high"][m].astype(bool)
    print("  %-10s %.2f vs %.2f (n=%d/%d) | median mg/kg in half %.2f" % (h, y[x].mean(), y[~x].mean(), x.sum(), (~x).sum(), RAW.mgkg0[m].median()))
y = T["dyskinesia by 3y"]; ok = y.notna()
mm = sm.Logit(y[ok], sm.add_constant(Xc[ok])).fit(disp=0)
print("  continuous mg/kg OR per SD in all eligible, adjusted: %.2f (%.2f, %.2f)" % (np.exp(mm.params["mgkg0"]), *np.exp(mm.conf_int().loc["mgkg0"])))
for h in ["discovery", "validation"]:
    k = ok & (T.half == h); mh = sm.Logit(y[k], sm.add_constant(Xc[k])).fit(disp=0)
    print("    %-10s %.2f (%.2f, %.2f)" % (h, np.exp(mh.params["mgkg0"]), *np.exp(mh.conf_int().loc["mgkg0"])))
