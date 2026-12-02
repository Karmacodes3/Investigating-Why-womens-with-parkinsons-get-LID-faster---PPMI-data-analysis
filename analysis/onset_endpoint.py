"""
DYSKINESIA ONSET AS AN ENDPOINT  (analysis plan fixed 17 Nov 2026, before running)

The transient / confirmed split was found on these data, so everything here is
exploratory description, not confirmation.

A. Who are the transient reporters?  First-ever positive Part IV visit, grouped by
   the NEXT visit: confirmed (positive again), transient (back to zero),
   unconfirmable (no later visit). Compared at the first positive visit on:
   item scores, time since levodopa, age, sex, dose, dose change before and
   after, new amantadine within 6 months, motor fluctuations, examiner-observed
   dyskinesia at the same visit, gap to next visit.
B. What happens to them?  Later positive / sustained dyskinesia after a transient
   report; and a time-varying Cox model for sustained dyskinesia with
   "prior transient report" as exposure, adjusted for the six clinical variables.
   Exposure switched on (i) at the reversion visit and (ii) at the first report:
   the two choices bias in opposite directions, so they bracket the answer.
C. Consistency across enrolment eras (not a validation: the split was chosen
   after the finding).
D. Do known risk factors look different under a confirmed-onset endpoint?
   Cox hazard ratios for the six clinical variables under: any, sustained,
   first-positive-confirmed, and transient onset; paired bootstrap for
   sustained vs any.
"""
import os, sys, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from scipy.stats import mannwhitneyu, fisher_exact
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv
warnings.filterwarnings("ignore")

data, blocks, bench = P.load_ppmi(verbose=False)
led, p4, p3 = P._read("LEDD_Concomitant_Medication_Log"), P._read("MDS-UPDRS_Part_IV"), P._read("MDS-UPDRS_Part_III")
ls = data.ls.dropna()

# ---- dose history (pipeline rules) -----------------------------------------
led["start"], led["stop"] = P._dt(led.STARTDT), P._dt(led.STOPDT)
name = led.LEDTRT.fillna("")
led["is_ld"] = name.str.contains(P.LD_PATTERN) & ~name.str.fullmatch(r"\s*carbidopa\s*", case=False)
led["LEDDn"] = pd.to_numeric(led.LEDD, errors="coerce")
led["factor"] = pd.to_numeric(led.LEDD.fillna("").str.extract(r"LD\s*x\s*([0-9.]+)")[0], errors="coerce")
strength = (pd.to_numeric(led.LEDDSTRMG, errors="coerce") * pd.to_numeric(led.LEDDOSE, errors="coerce") *
            pd.to_numeric(led.LEDDOSFRQ, errors="coerce"))
combo = led.factor.notna() & name.str.contains(P.COMBO_PATTERN)
led["ld_mg"] = np.where(combo, strength, np.where(led.is_ld & led.factor.isna(), led.LEDDn, np.nan))
led["amant"] = name.str.contains(r"amant|gocov|symmetrel|pk.?merz|osmolex", case=False)
ent = {k: g[["start", "stop", "ld_mg", "amant"]].values for k, g in led[led.start.notna()].groupby("PATNO")}


def ld_dose(pt, when):
    when = when + pd.Timedelta(days=14)   # [FIX-10] mid-month: month-resolution stop/start dates double-count on the 1st at changeovers
    act = [r for r in ent.get(pt, []) if r[0] <= when and (pd.isna(r[1]) or r[1] >= when)]
    return (np.nansum([r[2] for r in act]) if act else 0.0), any(r[3] for r in act)


# ---- visits -----------------------------------------------------------------
IT = ["NP4WDYSK", "NP4DYSKI", "NP4OFF", "NP4FLCTI", "NP4FLCTX"]
for c in IT:
    p4[c] = pd.to_numeric(p4[c], errors="coerce"); p4.loc[p4[c] > 4, c] = np.nan
p4["dt"] = P._dt(p4.INFODT)
v = p4[p4.PATNO.isin(ls.index) & p4.dt.notna() & p4[["NP4WDYSK", "NP4DYSKI"]].notna().any(axis=1)].copy()
v["t"] = (v.dt - v.PATNO.map(ls)).dt.days / 365.25
v = v[v.t > 0]
v["pos"] = (v.NP4WDYSK.fillna(0) > 0) | (v.NP4DYSKI.fillna(0) > 0)
v["fl"] = (v.NP4OFF.fillna(0) > 0) | (v.NP4FLCTI.fillna(0) > 0) | (v.NP4FLCTX.fillna(0) > 0)
v = v.sort_values(["PATNO", "dt", "pos"]).groupby(["PATNO", "dt"], as_index=False).last().sort_values(["PATNO", "t"])
p3["dy"] = pd.to_numeric(p3.DYSKPRES, errors="coerce"); p3["dt"] = P._dt(p3.INFODT)
exam = p3[p3.dy.isin([0, 1])].groupby(["PATNO", "dt"]).dy.max()

rows, tv = {}, []
for pt, g in v.groupby("PATNO"):
    t, pos = g.t.values, g.pos.values
    i = np.where(pos)[0]
    j = np.where(pos[:-1] & pos[1:])[0]
    r = dict(nvis=len(t), last=t[-1], grp="never")
    # sustained outcome, as pre-specified in outcome_arm.py
    if len(j): r["t_sus"], r["e_sus"] = t[j[0]], 1
    elif pos[-1] and len(t) >= 2: r["t_sus"], r["e_sus"] = t[-2], 0
    elif pos[-1]: r["t_sus"], r["e_sus"] = np.nan, np.nan
    else: r["t_sus"], r["e_sus"] = t[-1], 0
    r["t_any"], r["e_any"] = (t[i[0]], 1) if len(i) else (t[-1], 0)
    if len(i):
        k = i[0]; x = g.iloc[k]
        r["grp"] = "unconfirmable" if k == len(t) - 1 else ("confirmed" if pos[k + 1] else "transient")
        d0, am0 = ld_dose(pt, x["dt"])
        dpre = ld_dose(pt, x["dt"] - pd.DateOffset(months=6))[0]
        dpost, ampost = ld_dose(pt, x["dt"] + pd.DateOffset(months=6))
        r.update(t_first=t[k], s41=x.NP4WDYSK, s42=x.NP4DYSKI, fluct=float(x.fl), ld=d0, ld_pre=dpre, ld_post=dpost,
                 ld_cut=float(dpost < 0.9 * d0) if d0 > 0 else np.nan, ld_rise_before=float(d0 > 1.1 * dpre) if dpre > 0 else np.nan,
                 amant_at=float(am0), amant_new=float(ampost and not am0),
                 examiner=exam.get((pt, x["dt"]), np.nan), gap_next=(t[k + 1] - t[k]) if k < len(t) - 1 else np.nan)
        if r["grp"] == "transient":
            later = pos[k + 2:] if k + 2 <= len(t) else np.array([], bool)
            r.update(t_rev=t[k + 1], fu_after=t[-1] - t[k + 1], later_any=float(later.any()) if len(later) else np.nan,
                     later_sus=float(len(j) > 0) if len(later) else np.nan,
                     t_to_later=(t[k + 2:][later][0] - t[k + 1]) if later.any() else np.nan)
    rows[pt] = r
F = pd.DataFrame.from_dict(rows, orient="index").join(data[bench + ["ENROLL_DATE"]])
F["age_first"] = F.age + F.t_first
F["enroll_year"] = P._dt(F.ENROLL_DATE).dt.year

if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print("A. FIRST-EVER POSITIVE VISITS:", F.grp.value_counts().to_dict())
    G = F[F.grp.isin(["confirmed", "transient"])]
    print("\nitem 4.1 score at first positive (rows) by group:\n", pd.crosstab(G.s41, G.grp))
    print("\nitem 4.2 score at first positive by group:\n", pd.crosstab(G.s42, G.grp))
    out = []
    for c, kind in [("t_first", "med"), ("age_first", "med"), ("female", "pct"), ("s41", "ge2"), ("s42", "gt0"),
                    ("ld", "med"), ("ld_rise_before", "pct"), ("ld_cut", "pct"), ("amant_at", "pct"), ("amant_new", "pct"),
                    ("fluct", "pct"), ("examiner", "pct"), ("gap_next", "med"), ("np3", "med"), ("mgkg0", "med")]:
        a, b = G[G.grp == "confirmed"][c].dropna(), G[G.grp == "transient"][c].dropna()
        if kind == "med":
            s = ("%.2f" % a.median(), "%.2f" % b.median()); p = mannwhitneyu(a, b).pvalue
        else:
            f = (lambda x: x >= 2) if kind == "ge2" else ((lambda x: x > 0) if kind in ("gt0", "pct") else None)
            ya, yb = f(a), f(b)
            s = ("%.1f%%" % (100 * ya.mean()), "%.1f%%" % (100 * yb.mean()))
            p = fisher_exact([[ya.sum(), (~ya).sum()], [yb.sum(), (~yb).sum()]])[1]
        out.append(dict(variable=c + ("" if kind in ("med", "pct") else "_" + kind), confirmed=s[0], n_c=len(a), transient=s[1], n_t=len(b), p=p))
    T = pd.DataFrame(out); print("\n", T.round(4).to_string(index=False)); T.to_csv("transient_description.csv", index=False)

    print("\nB. LATER COURSE OF TRANSIENT REPORTERS")
    Tn = F[F.grp == "transient"]; W = Tn[Tn.later_any.notna()]
    print("transient n=%d | with >=1 visit after the reversion visit: %d | later positive again: %d (%.0f%%) | later sustained: %d (%.0f%%) | median time to next positive %.2f y | median follow-up after reversion %.2f y"
          % (len(Tn), len(W), W.later_any.sum(), 100 * W.later_any.mean(), W.later_sus.sum(), 100 * W.later_sus.mean(), W.t_to_later.median(), W.fu_after.median()))
    from lifelines import CoxTimeVaryingFitter
    C = F.dropna(subset=bench + ["t_sus", "e_sus"]); C = C[(C.nvis >= 2) & (C.t_sus > 0)]
    Z = (C[bench] - C[bench].mean()) / C[bench].std(); Z["female"] = C.female
    for label, col in [("exposure on at reversion visit", "t_rev"), ("exposure on at first report", "t_first")]:
        recs = []
        for pt, r in C.iterrows():
            sw = r[col] if r.grp == "transient" else np.nan
            base = Z.loc[pt].to_dict()
            if pd.notna(sw) and 0 < sw < r.t_sus:
                recs.append(dict(id=pt, start=0, stop=sw, event=0, prior_transient=0, **base))
                recs.append(dict(id=pt, start=sw, stop=r.t_sus, event=r.e_sus, prior_transient=1, **base))
            else:
                recs.append(dict(id=pt, start=0, stop=r.t_sus, event=r.e_sus, prior_transient=0, **base))
        L = pd.DataFrame(recs)
        m = CoxTimeVaryingFitter().fit(L, id_col="id", start_col="start", stop_col="stop", event_col="event")
        s = m.summary.loc["prior_transient"]
        print("sustained dyskinesia ~ prior transient report (%s): HR %.2f (%.2f, %.2f) p=%.3f | n=%d, events=%d, events after a transient report=%d"
              % (label, s["exp(coef)"], s["exp(coef) lower 95%"], s["exp(coef) upper 95%"], s["p"], L.id.nunique(), L.event.sum(), L[(L.prior_transient == 1)].event.sum()))

    print("\nC. CONSISTENCY ACROSS ENROLMENT ERAS")
    print("enrolment year distribution:", F.enroll_year.value_counts().sort_index().to_dict())
    era = np.where(F.enroll_year <= 2015, "2010-2015", "2016+")
    print(pd.crosstab(era, F.grp))
    for e_ in ["2010-2015", "2016+"]:
        g = F[(era == e_) & F.grp.isin(["confirmed", "transient"])]
        print("%s: first positives with a next visit %d, reverted %.1f%%" % (e_, len(g), 100 * (g.grp == "transient").mean()))

    print("\nD. HAZARD RATIOS OF THE CLINICAL VARIABLES BY ENDPOINT (per SD; female = yes vs no)")
    S = F.dropna(subset=bench + ["t_sus", "e_sus"]); S = S[(S.nvis >= 2) & (S.t_sus > 0) & (S.t_any > 0)].copy()
    S["t_cf"] = np.where(S.grp == "unconfirmable", S.t_sus, S.t_any); S["e_cf"] = (S.grp == "confirmed").astype(int)
    S["t_tr"] = S.t_cf; S["e_tr"] = (S.grp == "transient").astype(int)
    X = ((S[bench] - S[bench].mean()) / S[bench].std()); X["female"] = S.female; X = X.values
    ends = {"any": ("t_any", "e_any"), "sustained": ("t_sus", "e_sus"), "first-confirmed": ("t_cf", "e_cf"), "transient": ("t_tr", "e_tr")}

    def coefs(idx):
        o = {}
        for k, (tc, ec) in ends.items():
            y = Surv.from_arrays(S[ec].values[idx].astype(bool), S[tc].values[idx])
            o[k] = CoxPHSurvivalAnalysis(alpha=1e-4).fit(X[idx], y).coef_
        return o
    full = coefs(np.arange(len(S))); rng = np.random.default_rng(42); B = []
    for _ in range(1000):
        B.append(coefs(rng.integers(0, len(S), len(S))))
    res = []
    for q, var in enumerate(bench):
        row = dict(variable=var)
        for k in ends:
            b = np.array([x[k][q] for x in B]); lo, hi = np.percentile(b, [2.5, 97.5])
            row[k] = "%.2f (%.2f, %.2f)" % (np.exp(full[k][q]), np.exp(lo), np.exp(hi))
        dlt = np.array([x["sustained"][q] - x["any"][q] for x in B]); lo, hi = np.percentile(dlt, [2.5, 97.5])
        row["sustained/any"] = "%.2f (%.2f, %.2f)" % (np.exp(full["sustained"][q] - full["any"][q]), np.exp(lo), np.exp(hi))
        dlt = np.array([x["first-confirmed"][q] - x["transient"][q] for x in B]); lo, hi = np.percentile(dlt, [2.5, 97.5])
        row["confirmed/transient"] = "%.2f (%.2f, %.2f)" % (np.exp(full["first-confirmed"][q] - full["transient"][q]), np.exp(lo), np.exp(hi))
        res.append(row)
    print("n=%d | events:" % len(S), {k: int(S[e].sum()) for k, (t_, e) in ends.items()})
    H = pd.DataFrame(res); print(H.to_string(index=False)); H.to_csv("endpoint_hazard_ratios.csv", index=False)
