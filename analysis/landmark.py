"""
LANDMARK ANALYSIS -- is dyskinesia decided after baseline?   (pre-specified 16 Nov 2026)

At landmark s = 1, 2, 3 years after levodopa start:
  at risk   complete benchmark; >=1 Part IV visit in [0, s], ALL visits up to s
            dyskinesia-free; >=1 visit after s
  outcome   time from s to first dyskinesia (4.1 or 4.2 > 0); censored at last visit
  M0        baseline benchmark (6 variables, measured before levodopa)
  M1        M0 + TREATMENT COURSE up to s: total LEDD and levodopa-only dose at
            s, cumulative LEDD over [0, s], change in LEDD since initiation,
            levodopa mg/kg at s
  M2        M1 + CLINICAL COURSE up to s: latest OFF UPDRS-III, its change from
            baseline, motor fluctuations (4.3/4.4/4.5 > 0) at any visit up to s
Exposure is read strictly BEFORE the landmark (last sample one month before s).
Amantadine is deliberately NOT a feature: it is prescribed because of dyskinesia.
Sensitivity: exposure lagged a further 6 months.
Model: ridge Cox, nested CV, 5 seeds; paired bootstrap on C(M1)-C(M0), C(M2)-C(M0).
"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P

data, blocks, bench = P.load_ppmi(verbose=False)
led, p4, p3 = P._read("LEDD_Concomitant_Medication_Log"), P._read("MDS-UPDRS_Part_IV"), P._read("MDS-UPDRS_Part_III")
base = data.dropna(subset=bench + ["ls"]).copy()
ls = base.ls

# --- dose history (same rules as the pipeline: sum of active lines, text LEDD = factor x levodopa) ---
led["start"], led["stop"] = P._dt(led.STARTDT), P._dt(led.STOPDT)
name = led.LEDTRT.fillna("")
led["is_ld"] = name.str.contains(P.LD_PATTERN) & ~name.str.fullmatch(r"\s*carbidopa\s*", case=False)
led["LEDDn"] = pd.to_numeric(led.LEDD, errors="coerce")
led["factor"] = pd.to_numeric(led.LEDD.fillna("").str.extract(r"LD\s*x\s*([0-9.]+)")[0], errors="coerce")
strength = (pd.to_numeric(led.LEDDSTRMG, errors="coerce") * pd.to_numeric(led.LEDDOSE, errors="coerce") *
            pd.to_numeric(led.LEDDOSFRQ, errors="coerce"))
combo = led.factor.notna() & name.str.contains(P.COMBO_PATTERN)
led["ld_mg"] = np.where(combo, strength, np.where(led.is_ld & led.factor.isna(), led.LEDDn, np.nan))
led["other_mg"] = np.where(~led.is_ld & led.factor.isna(), led.LEDDn, np.nan)
led["amant"] = name.str.contains(r"amant|gocov|symmetrel|pk.?merz|osmolex", case=False)
ent = {k: g[["start", "stop", "ld_mg", "other_mg", "factor", "amant"]].values
       for k, g in led[led.start.notna() & led.PATNO.isin(base.index)].groupby("PATNO")}


def dose(pt, when):
    when = when + pd.Timedelta(days=14)   # [FIX-10] mid-month: month-resolution stop/start dates double-count on the 1st at changeovers
    act = [r for r in ent.get(pt, []) if r[0] <= when and (pd.isna(r[1]) or r[1] >= when)]
    ld = np.nansum([r[2] for r in act]) if act else 0.0
    oth = np.nansum([r[3] for r in act if not r[5]]) if act else 0.0       # amantadine excluded from LEDD here
    f = max([r[4] for r in act if pd.notna(r[4])], default=0.0)
    return ld * (1 + f) + oth, ld, any(r[5] for r in act)


for c in ["NP4WDYSK", "NP4DYSKI", "NP4OFF", "NP4FLCTI", "NP4FLCTX"]:
    p4[c] = pd.to_numeric(p4[c], errors="coerce"); p4.loc[p4[c] > 4, c] = np.nan
p4["dt"] = P._dt(p4.INFODT)
v = p4[p4.PATNO.isin(base.index) & p4.dt.notna() & p4[["NP4WDYSK", "NP4DYSKI"]].notna().any(axis=1)].copy()
v["t"] = (v.dt - v.PATNO.map(ls)).dt.days / 365.25
v = v[v.t >= 0]
v["pos"] = (v.NP4WDYSK.fillna(0) > 0) | (v.NP4DYSKI.fillna(0) > 0)
v["fl"] = (v.NP4OFF.fillna(0) > 0) | (v.NP4FLCTI.fillna(0) > 0) | (v.NP4FLCTX.fillna(0) > 0)
v = v.groupby(["PATNO", "t"], as_index=False)[["pos", "fl"]].max().sort_values(["PATNO", "t"])

p3["NP3TOT"] = pd.to_numeric(p3.NP3TOT, errors="coerce"); p3["dt"] = P._dt(p3.INFODT)
off = p3[p3.PATNO.isin(base.index) & p3.NP3TOT.notna() & ((p3.PDTRTMNT == "0") | (p3.PDSTATE == "OFF"))].copy()
off["t"] = (off.dt - off.PATNO.map(ls)).dt.days / 365.25

TREAT = ["ledd_s", "ld_s", "cum_ledd", "d_ledd", "ldkg_s"]
COURSE = ["np3_s", "d_np3", "fluct_s"]


def build(s, lag=0.0):
    rows = {}
    for pt, g in v.groupby("PATNO"):
        t, pos = g.t.values, g.pos.values
        pre, post = t <= s, t > s
        if not pre.any() or pos[pre].any() or not post.any():
            continue
        i = np.where(pos & post)[0]
        tt, ev = (t[i[0]] - s, 1) if len(i) else (t[-1] - s, 0)
        t0 = ls[pt]
        months = np.arange(1, int(round((s - lag) * 12)))          # monthly samples, strictly before s - lag
        ds = [dose(pt, t0 + pd.DateOffset(months=int(m)))[:2] for m in months]
        tot = np.array([d[0] for d in ds]); ldv = np.array([d[1] for d in ds])
        o = off[(off.PATNO == pt) & (off.t > 0) & (off.t <= s - lag)].sort_values("t")
        np3s = o.NP3TOT.iloc[-1] if len(o) else np.nan
        rows[pt] = dict(time=tt, ev=ev, ledd_s=tot[-1], ld_s=ldv[-1], cum_ledd=tot.mean() * (s - lag) / 1000,
                        d_ledd=tot[-1] - base.ledd0[pt], ldkg_s=ldv[-1] / base.wgt[pt],
                        np3_s=np3s, d_np3=np3s - base.np3[pt],
                        fluct_s=float(g.fl.values[t <= s - lag].any()) if (t <= s - lag).any() else 0.0,
                        amant_s=float(dose(pt, t0 + pd.DateOffset(months=int(months[-1])))[2]))
    d = base[bench].join(pd.DataFrame.from_dict(rows, orient="index"), how="inner")
    return d[d.time > 0]


def evaluate(d, label, rng):
    e, t = d.ev.astype(bool).values, d.time.values
    sets = {"M0": bench, "M1": bench + TREAT, "M2": bench + TREAT + COURSE}
    R = {k: [P.out_of_fold_risk(d[c].values.astype(float), e, t, s) for s in range(P.N_SEEDS)] for k, c in sets.items()}
    C = {k: np.mean([P._cidx(e, t, r) for r in R[k]]) for k in R}
    B = {k: [] for k in R}
    for _ in range(1000):
        i = rng.integers(0, len(d), len(d))
        for k in R:
            B[k].append(np.mean([P._cidx(e[i], t[i], r[i]) for r in R[k]]))
    B = {k: np.array(x) for k, x in B.items()}
    out = dict(analysis=label, n=len(d), events=int(e.sum()), C_M0=C["M0"], C_M1=C["M1"], C_M2=C["M2"])
    for k in ["M1", "M2"]:
        dl = B[k] - B["M0"]
        out["d" + k], out["d%s_lo" % k], out["d%s_hi" % k] = C[k] - C["M0"], *np.percentile(dl, [2.5, 97.5])
    print("%-22s n=%3d ev=%3d | M0 %.3f | +treatment %.3f  d=%+.3f (%+.3f, %+.3f) | +clinical course %.3f  d=%+.3f (%+.3f, %+.3f)" %
          (label, out["n"], out["events"], C["M0"], C["M1"], out["dM1"], out["dM1_lo"], out["dM1_hi"],
           C["M2"], out["dM2"], out["dM2_lo"], out["dM2_hi"]), flush=True)
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    res = []
    for s in (1, 2, 3):
        d = build(s)
        g = d.groupby("ev")
        print("\nlandmark %dy: raw medians by later dyskinesia (0 = no, 1 = yes)" % s)
        print(g[["ledd_s", "ld_s", "cum_ledd", "d_ledd", "np3_s", "fluct_s", "amant_s"]].agg(
            lambda x: round(x.mean(), 3) if x.name in ("fluct_s", "amant_s") else x.median()).to_string())
        print("OFF UPDRS-III at landmark missing: %d of %d" % (d.np3_s.isna().sum(), len(d)))
        res.append(evaluate(d, "landmark %dy" % s, rng))
    res.append(evaluate(build(2, lag=0.5), "landmark 2y, lag 6mo", rng))
    res.append(evaluate(build(3, lag=0.5), "landmark 3y, lag 6mo", rng))
    pd.DataFrame(res).to_csv("landmark_results.csv", index=False)
