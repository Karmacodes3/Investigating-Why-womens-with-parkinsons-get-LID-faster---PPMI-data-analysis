"""
CLASS ASSOCIATION RULES   (plan fixed 17 Nov 2026, before any rule was seen)

For each outcome:  {up to 3 pre-levodopa items}  ->  outcome   (risk or protective)
  mining       FP-growth on the DISCOVERY half, min support 5% of eligible, >= 15 patients
  rule stats   confidence = outcome rate in patients with all items;
               comparison  = patients in whom those variables were OBSERVED but the
               itemset does not hold (missing data never counts as 'not having' an item);
               lift, Fisher exact p; BH-FDR across all rules for that outcome
  productive   a 2- or 3-item rule is kept only if EVERY item adds, in the rule's
               direction, beyond the rule without it (Fisher p < 0.05 within the cover
               of the smaller rule) -- this removes rules that just ride on one strong item
  candidate    productive and discovery q < 0.20
  CONFIRMED    validation half: same direction, Fisher one-sided p < 0.05, and every
               item still adds in the same direction (point estimate)
"""
import os, sys, itertools, numpy as np, pandas as pd
from mlxtend.frequent_patterns import fpgrowth
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

T = pd.read_pickle("pattern_items.pkl"); SRC = pd.read_pickle("pattern_item_source.pkl"); RAW = pd.read_pickle("pattern_raw.pkl")
OUTS = ["dyskinesia by 3y", "sustained dyskinesia by 5y", "moderate+ dyskinesia by 5y", "wearing-off by 3y"]
ITEMS = [c for c in T.columns if c not in OUTS + ["half"]]
B = T[ITEMS].fillna(False).astype(bool)
OBS = pd.DataFrame({c: (RAW[SRC[c]].notna() if SRC.get(c) else pd.Series(True, index=T.index)) for c in ITEMS})


def stats(rows, A, y):
    obs = OBS.loc[rows, list(A)].all(axis=1); cov = B.loc[rows, list(A)].all(axis=1)
    a = int((cov & (y == 1)).sum()); b = int((cov & (y == 0)).sum())
    c = int((obs & ~cov & (y == 1)).sum()); d = int((obs & ~cov & (y == 0)).sum())
    if a + b == 0 or c + d == 0: return None
    conf, base = a / (a + b), c / (c + d)
    return dict(n=a + b, conf=conf, comp=base, lift=conf / max((a + c) / (a + b + c + d), 1e-9), rr=conf / max(base, 1e-9),
                p=fisher_exact([[a, b], [c, d]])[1], a=a, b=b, c=c, d=d)


def adds(rows, A, x, y, direction):
    """does item x add to A\\{x}, in the given direction, among those in cover(A\\{x}) with x observed?"""
    rest = [i for i in A if i != x]
    m = B.loc[rows, rest].all(axis=1) & OBS.loc[rows, x] if rest else OBS.loc[rows, x]
    yy, xx = y[m], B.loc[rows, x][m]
    a, b = int(((xx) & (yy == 1)).sum()), int(((xx) & (yy == 0)).sum()); c, d = int(((~xx) & (yy == 1)).sum()), int(((~xx) & (yy == 0)).sum())
    if a + b == 0 or c + d == 0: return 1.0, 0.0
    diff = a / (a + b) - c / (c + d)
    alt = "greater" if direction > 0 else "less"
    return fisher_exact([[a, b], [c, d]], alternative=alt)[1], diff


allrows = []
for oc in OUTS:
    y_all = T[oc]
    disc = T.index[(T.half == "discovery") & y_all.notna()]; val = T.index[(T.half == "validation") & y_all.notna()]
    ms = max(0.05, 15 / len(disc))
    fi = fpgrowth(B.loc[disc], min_support=ms, use_colnames=True, max_len=3)
    sets = [tuple(sorted(s)) for s in fi.itemsets if len({SRC.get(i) or i for i in s}) == len(s)]
    R = []
    for A_ in sets:
        s = stats(disc, A_, y_all[disc])
        if s and s["n"] >= 15: R.append(dict(outcome=oc, rule=" & ".join(A_), k=len(A_), items=A_, **s))
    R = pd.DataFrame(R)
    R["q"] = multipletests(R.p, method="fdr_bh")[1]
    R["direction"] = np.sign(R.rr - 1)
    prod = []
    for _, r in R.iterrows():
        if r.k == 1: prod.append(True); continue
        ok = all((lambda pv: pv[0] < 0.05 and np.sign(pv[1]) == r.direction)(adds(disc, r["items"], x, y_all[disc], r.direction)) for x in r["items"])
        prod.append(ok)
    R["productive"] = prod
    C = R[R.productive & (R.q < 0.20)].copy()
    conf_rows = []
    for _, r in C.iterrows():
        s = stats(val, r["items"], y_all[val])
        if s is None: conf_rows.append(dict(v_n=0)); continue
        a, b, c, d = s["a"], s["b"], s["c"], s["d"]
        pv = fisher_exact([[a, b], [c, d]], alternative="greater" if r.direction > 0 else "less")[1]
        each = all(np.sign(adds(val, r["items"], x, y_all[val], r.direction)[1]) == r.direction for x in r["items"]) if r.k > 1 else True
        conf_rows.append(dict(v_n=s["n"], v_conf=s["conf"], v_comp=s["comp"], v_rr=s["rr"], v_p=pv, v_each_adds=each,
                              confirmed=bool(np.sign(s["rr"] - 1) == r.direction and pv < 0.05 and each)))
    C = pd.concat([C.reset_index(drop=True), pd.DataFrame(conf_rows)], axis=1)
    print("\n=== %s | discovery n=%d (rate %.2f), validation n=%d (rate %.2f) | itemsets tested %d | productive %d | candidates (q<0.20) %d | CONFIRMED %d"
          % (oc, len(disc), y_all[disc].mean(), len(val), y_all[val].mean(), len(R), R.productive.sum(), len(C), int(C.get("confirmed", pd.Series(dtype=bool)).sum())))
    if len(C):
        show = C.sort_values(["confirmed", "q"], ascending=[False, True])
        for _, r in show.iterrows():
            print("  %s %-62s disc: n=%3d rate %.2f vs %.2f RR %.2f q=%.3f | valid: n=%3s rate %s vs %s RR %s p=%s" %
                  ("CONFIRMED" if r.confirmed else "  not rep", r.rule[:62], r.n, r.conf, r.comp, r.rr, r.q,
                   int(r.v_n), "%.2f" % r.v_conf if r.v_n else "-", "%.2f" % r.v_comp if r.v_n else "-", "%.2f" % r.v_rr if r.v_n else "-", "%.3f" % r.v_p if r.v_n else "-"))
    allrows.append(C.drop(columns=["items"]))
pd.concat(allrows).to_csv("pattern_rules.csv", index=False)
