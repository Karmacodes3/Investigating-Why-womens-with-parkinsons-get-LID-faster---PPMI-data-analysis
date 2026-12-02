"""
POSITIVE CONTROL  (pre-specified 16 Nov 2026)

Same patients, time origin (levodopa start), benchmark, modality blocks, model
and test as the main audit. ONLY the outcome is swapped, for two milestones the
modalities are expected to relate to:
  hy3   time to Hoehn & Yahr stage >= 3 (postural instability); patients already
        at stage >= 3 on or before the origin are excluded
  cog   time to MoCA <= 21; patients with MoCA <= 21 on or before the origin, or
        no pre-origin MoCA, are excluded
Stated in advance: non-motor -> cog is close to tautological (the block holds
baseline MoCA). It checks that the pipeline detects a real gain on real data;
the informative controls are DaTscan / SAA / DTI -> either outcome and
non-motor -> hy3.
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P

data, blocks, bench = P.load_ppmi(verbose=False)
ls = data.ls.dropna()


def milestone(df, col, hit, name):
    d = df[df.PATNO.isin(ls.index) & df[col].notna() & df.dt.notna()].copy()
    d["t"] = (d.dt - d.PATNO.map(ls)).dt.days / 365.25
    d["hit"] = hit(d[col])
    rows = {}
    for pt, g in d.sort_values("t").groupby("PATNO"):
        pre, post = g[g.t <= 0], g[g.t > 0]
        if len(pre) == 0 or pre.hit.any() or len(post) == 0:
            continue
        h = post[post.hit]
        rows[pt] = {"time_" + name: h.t.iloc[0] if len(h) else post.t.iloc[-1], "ev_" + name: int(len(h) > 0)}
    return pd.DataFrame.from_dict(rows, orient="index")


p3 = P._read("MDS-UPDRS_Part_III"); p3["dt"] = P._dt(p3.INFODT)
p3["NHY"] = pd.to_numeric(p3.NHY, errors="coerce"); p3.loc[p3.NHY > 5, "NHY"] = np.nan
mo = P._read("Montreal_Cognitive_Assessment"); mo["dt"] = P._dt(mo.INFODT)
mo["MCATOT"] = pd.to_numeric(mo.MCATOT, errors="coerce")
D = data.join(milestone(p3, "NHY", lambda s: s >= 3, "hy3")).join(milestone(mo, "MCATOT", lambda s: s <= 21, "cog"))

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    res = []
    for oc, lab in [("hy3", "H&Y >= 3"), ("cog", "MoCA <= 21")]:
        for m, cols in blocks.items():
            d = D.copy(); d["time"], d["ev"] = d["time_" + oc], d["ev_" + oc]
            d = d.dropna(subset=["time", "ev"] + bench); d = d[d.time > 0]
            d = d[d[cols].notna().all(axis=1)]
            if d.ev.sum() < 40:
                print("%-11s %-11s n=%4d ev=%3d  insufficient events" % (lab, m, len(d), d.ev.sum()), flush=True); continue
            r = P.compare(d, bench, cols, rng=rng); r.update(outcome=lab, modality=m); res.append(r)
            print("%-11s %-11s n=%4d ev=%3d bench=%.3f +mod=%.3f delta=%+.4f (%+.4f, %+.4f) p=%.3f" %
                  (lab, m, r["n"], r["events"], r["bench"], r["mod"], r["delta"], r["lo"], r["hi"], r["p"]), flush=True)
    pd.DataFrame(res).to_csv("positive_control_results.csv", index=False)
