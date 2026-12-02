"""
OUTCOME-FIDELITY ARM  (definitions fixed 16 Nov 2026, before any result)

Question: with the same patients, features and model, does prediction improve
when dyskinesia is defined more strictly?

  any        first Part IV visit with 4.1 > 0 or 4.2 > 0                    (current primary)
  mod        first Part IV visit with 4.1 >= 2                               (current)
  sustained  first positive Part IV visit that is followed by a positive
             NEXT visit. A positive at the last visit cannot be confirmed:
             the patient is censored at the visit before it.
  examiner   first Part III exam (any medication state) with DYSKPRES = 1
  both       patient-reported AND examiner-observed: time when the later of
             the two first occurs

Same patients for every definition: complete benchmark, >=2 post-levodopa
Part IV visits, >=1 post-levodopa DYSKPRES rating, time > 0 for all outcomes.
Model: ridge Cox, nested CV, 5 seeds (identical to the main audit).
Comparison: paired bootstrap of C(strict) - C(any) on the same patients.
Also reported: Uno's C at 5 years (less sensitive to the censoring pattern,
which differs between definitions).
"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
from sksurv.metrics import concordance_index_ipcw
from sksurv.util import Surv

data, blocks, bench = P.load_ppmi(verbose=False)
p4, p3 = P._read("MDS-UPDRS_Part_IV"), P._read("MDS-UPDRS_Part_III")
ls = data.ls.dropna()

for c in ["NP4WDYSK", "NP4DYSKI"]:
    p4[c] = pd.to_numeric(p4[c], errors="coerce"); p4.loc[p4[c] > 4, c] = np.nan
p4["dt"] = P._dt(p4.INFODT)
v = p4[p4.PATNO.isin(ls.index) & p4.dt.notna() & p4[["NP4WDYSK", "NP4DYSKI"]].notna().any(axis=1)].copy()
v["t"] = (v.dt - v.PATNO.map(ls)).dt.days / 365.25
v = v[v.t >= 0]
v["pos"] = (v.NP4WDYSK.fillna(0) > 0) | (v.NP4DYSKI.fillna(0) > 0)
v["mod"] = v.NP4WDYSK.fillna(0) >= 2
v = v.groupby(["PATNO", "t"], as_index=False)[["pos", "mod"]].max().sort_values(["PATNO", "t"])

p3["dy"] = pd.to_numeric(p3.DYSKPRES, errors="coerce"); p3["dt"] = P._dt(p3.INFODT)
x = p3[p3.PATNO.isin(ls.index) & p3.dt.notna() & p3.dy.isin([0, 1])].copy()
x["t"] = (x.dt - x.PATNO.map(ls)).dt.days / 365.25
x = x[x.t >= 0].groupby(["PATNO", "t"], as_index=False).dy.max().sort_values(["PATNO", "t"])

rows, audit = {}, dict(first_pos=0, confirmed_next=0, terminal_unconfirmed=0, reverted_next=0)
for pt, g in v.groupby("PATNO"):
    t, pos, mod = g.t.values, g.pos.values, g["mod"].values
    r = {"nvis": len(t)}
    i = np.where(pos)[0]
    r["time_any"], r["ev_any"] = (t[i[0]], 1) if len(i) else (t[-1], 0)
    i = np.where(mod)[0]
    r["time_mod"], r["ev_mod"] = (t[i[0]], 1) if len(i) else (t[-1], 0)
    j = np.where(pos[:-1] & pos[1:])[0]
    if len(j):
        r["time_sustained"], r["ev_sustained"] = t[j[0]], 1
    elif pos[-1] and len(t) >= 2:
        r["time_sustained"], r["ev_sustained"] = t[-2], 0
    elif pos[-1]:
        r["time_sustained"], r["ev_sustained"] = np.nan, np.nan
    else:
        r["time_sustained"], r["ev_sustained"] = t[-1], 0
    i = np.where(pos)[0]
    if len(i):
        audit["first_pos"] += 1
        if i[0] == len(t) - 1: audit["terminal_unconfirmed"] += 1
        elif pos[i[0] + 1]: audit["confirmed_next"] += 1
        else: audit["reverted_next"] += 1
    rows[pt] = r
O = pd.DataFrame.from_dict(rows, orient="index")
ex = {}
for pt, g in x.groupby("PATNO"):
    t, dy = g.t.values, g.dy.values
    i = np.where(dy == 1)[0]
    ex[pt] = {"time_examiner": t[i[0]] if len(i) else t[-1], "ev_examiner": int(len(i) > 0), "last_exam": t[-1]}
O = O.join(pd.DataFrame.from_dict(ex, orient="index"))
last_p4 = v.groupby("PATNO").t.max()
both = (O.ev_any == 1) & (O.ev_examiner == 1)
O["ev_both"] = both.astype(int)
O["time_both"] = np.where(both, np.maximum(O.time_any, O.time_examiner), np.minimum(last_p4.reindex(O.index), O.last_exam))
O.loc[O.time_examiner.isna(), ["ev_both", "time_both"]] = np.nan

OUT = ["any", "mod", "sustained", "examiner", "both"]
D = data[bench + sum(blocks.values(), [])].join(O)
ok = D[bench].notna().all(axis=1) & (D.nvis >= 2)
for o in OUT:
    ok &= D["time_" + o].notna() & (D["time_" + o] > 0)
D = D[ok]

if __name__ == "__main__":
    print("first-ever positive Part IV visits: %(first_pos)d | positive again at next visit %(confirmed_next)d | "
          "reverted at next visit %(reverted_next)d | no later visit %(terminal_unconfirmed)d" % audit)
    print("common patient set: n = %d" % len(D))
    print("events:", {o: int(D["ev_" + o].sum()) for o in OUT})
    print("median follow-up (y):", {o: round(D["time_" + o].median(), 2) for o in OUT})
    print("cross-tab patient-reported (any) x examiner-observed:\n", pd.crosstab(D.ev_any, D.ev_examiner))
    rng = np.random.default_rng(42)
    X = D[bench].values.astype(float)
    R, res = {}, []
    for o in OUT:
        e, t = D["ev_" + o].astype(bool).values, D["time_" + o].values
        R[o] = [P.out_of_fold_risk(X, e, t, s) for s in range(P.N_SEEDS)]
        c = np.mean([P._cidx(e, t, r) for r in R[o]])
        y = Surv.from_arrays(e, t)
        try: uno = np.mean([concordance_index_ipcw(y, y, r, tau=5.0)[0] for r in R[o]])
        except Exception as ex_: uno = np.nan
        res.append(dict(outcome=o, n=len(D), events=int(e.sum()), C=c, uno5=uno))
    # paired bootstrap: C(strict) - C(any), and a CI for each C
    B = {o: [] for o in OUT}
    for _ in range(1000):
        i = rng.integers(0, len(D), len(D))
        for o in OUT:
            e, t = D["ev_" + o].astype(bool).values[i], D["time_" + o].values[i]
            B[o].append(np.mean([P._cidx(e, t, r[i]) for r in R[o]]))
    B = {o: np.array(b) for o, b in B.items()}
    for r in res:
        o = r["outcome"]
        r["C_lo"], r["C_hi"] = np.percentile(B[o], [2.5, 97.5])
        dlt = B[o] - B["any"]
        r["diff_vs_any"] = r["C"] - res[0]["C"]
        r["d_lo"], r["d_hi"] = np.percentile(dlt, [2.5, 97.5]) if o != "any" else (np.nan, np.nan)
    T = pd.DataFrame(res)
    print("\nBENCHMARK DISCRIMINATION BY OUTCOME DEFINITION (ridge Cox, same patients)")
    print(T.round(4).to_string(index=False))
    T.to_csv("outcome_arm_benchmark.csv", index=False)

    # does a modality add value once the outcome is cleaner?
    inc = []
    for o in OUT:
        for m in ["DaTscan", "NM (no RBD)", "SAA"]:
            d = D[D[blocks[m]].notna().all(axis=1)].copy()
            d["time"], d["ev"] = d["time_" + o], d["ev_" + o]
            if d.ev.sum() < 40:
                print("%-10s %-11s insufficient events (%d)" % (o, m, d.ev.sum())); continue
            r = P.compare(d, bench, blocks[m], rng=rng); r.update(outcome=o, modality=m); inc.append(r)
            print("%-10s %-11s n=%4d ev=%3d bench=%.3f +mod=%.3f delta=%+.4f (%+.4f, %+.4f)" %
                  (o, m, r["n"], r["events"], r["bench"], r["mod"], r["delta"], r["lo"], r["hi"]), flush=True)
    pd.DataFrame(inc).to_csv("outcome_arm_incremental.csv", index=False)
