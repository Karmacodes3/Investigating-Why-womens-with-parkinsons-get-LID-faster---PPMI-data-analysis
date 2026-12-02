import os, sys, numpy as np, pandas as pd, statsmodels.api as sm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P, outcome_definitions as A
T = pd.read_pickle("pattern_items.pkl"); RAW = pd.read_pickle("pattern_raw.pkl")
data, blocks, bench = P.load_ppmi(verbose=False)
Xc = data.loc[T.index, bench].copy(); Xc = (Xc - Xc.mean()) / Xc.std(); Xc["female"] = data.loc[T.index, "female"]
O = A.O.reindex(T.index)
ex3 = pd.Series(np.where(O.time_examiner.isna(), np.nan, np.where((O.ev_examiner == 1) & (O.time_examiner <= 3), 1.0, np.where(O.time_examiner >= 3, 0.0, np.nan))), index=T.index)
def rule(items): return pd.concat([T[i].fillna(False).astype(bool) for i in items], axis=1).all(axis=1).astype(float)
def obs(items): return pd.concat([T[i].notna() for i in items], axis=1).all(axis=1)
def adj(y, x, ok, extra=None):
    Z = Xc[ok].copy(); Z["x"] = x[ok]
    if extra is not None: Z = Z.join(extra[ok])
    Z = Z.dropna(); m = sm.Logit(y[Z.index], sm.add_constant(Z)).fit(disp=0, method="bfgs", maxiter=500)
    return "OR %.2f (%.2f, %.2f) n=%d" % (np.exp(m.params["x"]), *np.exp(m.conf_int().loc["x"]), len(Z))
print("1. Is 'low MoCA + low dose -> less dyskinesia' an under-reporting artefact?")
for its in (["MoCA <26", "initial LEDD low"], ["LD mg/kg low", "MoCA low"], ["MoCA <26"]):
    x = rule(its)
    for lab, y in [("patient-reported by 3y", T["dyskinesia by 3y"]), ("EXAMINER-observed by 3y", ex3)]:
        ok = y.notna() & obs(its); print("   %-32s %-24s rate %.2f vs %.2f | adjusted %s" % (" & ".join(its), lab, y[ok & (x == 1)].mean(), y[ok & (x == 0)].mean(), adj(y, x, ok)))
print("\n2. SAA time-to-threshold and wearing-off, continuous (per SD, faster seeding = lower TTT)")
saa = P._read("SAA_Biospecimen_Analysis_Results")
s = saa[(saa.COHORT == "PD") & saa.CLINICAL_EVENT.isin(["BL", "SC"]) & saa.Fmax_24h_Rep1.notna()].drop_duplicates("PATNO").set_index("PATNO")
ry = pd.to_datetime(s.RUNDATE, errors="coerce").dt.year.reindex(T.index).rename("run_year")
ttt = ((RAW.TTT_24h - RAW.TTT_24h.mean()) / RAW.TTT_24h.std())
for oc in ["wearing-off by 3y", "dyskinesia by 3y"]:
    y = T[oc]; ok = y.notna() & ttt.notna()
    for sex, m in [("all", ok), ("men", ok & (data.female.reindex(T.index) == 0)), ("women", ok & (data.female.reindex(T.index) == 1))]:
        print("   %-18s %-5s TTT per SD %s" % (oc, sex, adj(y, ttt, m, extra=ry.to_frame())))
