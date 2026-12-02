"""
BUC ICEBERG CUBE (Beyer & Ramakrishnan, 1999)   (plan fixed 17 Nov 2026)

Dimensions: the 11 level-1 attributes observed in >= 50% of patients (nigral FA excluded).
Measures:   COUNT and SUM(outcome)  ->  outcome rate per cell.
Iceberg condition: COUNT >= 20 (discovery half). BUC computes the cube bottom-up,
partitioning on one dimension at a time and pruning any partition below the
threshold (anti-monotone), with dimensions ordered by decreasing cardinality.
A missing value never forms a partition.
Interesting cells (decided in advance):
  - rate differs from the whole eligible group: Fisher, BH-FDR q < 0.20, and
  - differs in the same direction from EVERY parent cell (one dimension dropped),
    Fisher p < 0.05 for cell vs (parent minus cell)
  - CONFIRMED if, in the validation half, the cell differs from the rest in the same
    direction (one-sided p < 0.05) and keeps the same direction against every parent.
"""
import os, sys, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aoi_buc_data as Q
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

DIMS = [c for c in Q.L1.columns if Q.L1[c].notna().mean() >= 0.5]
DIMS = sorted(DIMS, key=lambda c: -Q.L1[c].nunique())
MINSUP = 20


def buc(X, y, minsup):
    """X: object array (n x d) with None for missing; returns {cell tuple: (count, sum)} ; cell uses '*' for ALL"""
    d = X.shape[1]; out = {}
    def rec(idx, start, cell):
        out[tuple(cell)] = (len(idx), int(y[idx].sum()))
        for j in range(start, d):
            col = X[idx, j]
            for val in pd.unique(col[pd.notna(col)]):
                part = idx[col == val]
                if len(part) >= minsup:                    # iceberg pruning
                    cell[j] = val; rec(part, j + 1, cell); cell[j] = "*"
    rec(np.arange(len(y)), 0, ["*"] * d)
    return out


def cell_stats(X, y, cell):
    m = np.ones(len(y), bool)
    for j, v in enumerate(cell):
        if v != "*": m &= (X[:, j] == v)
    return m


def run(oc):
    yall = Q.OUTS[oc]
    res = {}
    for h in ["discovery", "validation"]:
        idx = Q.HALF.index[(Q.HALF == h) & yall.notna()]
        X = Q.L1.loc[idx, DIMS].astype(object).where(Q.L1.loc[idx, DIMS].notna(), None).values; y = yall[idx].values.astype(int)
        res[h] = (X, y)
    X, y = res["discovery"]
    t0 = time.time(); cube = buc(X, y, MINSUP); el = time.time() - t0
    full_cells = int(np.prod([Q.L1[c].nunique() + 1 for c in DIMS]))
    print("\n" + "=" * 110 + "\nBUC -- %s | discovery n=%d, rate %.2f | dimensions %d | possible cells %s | iceberg cells (COUNT >= %d) %d | %.1fs"
          % (oc, len(y), y.mean(), len(DIMS), format(full_cells, ","), MINSUP, len(cube), el))
    by_k = pd.Series([sum(v != "*" for v in c) for c in cube]).value_counts().sort_index().to_dict(); print("   iceberg cells by number of dimensions:", by_k)
    rows = []
    N, S = len(y), y.sum()
    for cell, (n, s) in cube.items():
        k = sum(v != "*" for v in cell)
        if k == 0: continue
        m = cell_stats(X, y, cell)
        # observed denominator: patients with the cell's dimensions observed
        obs = np.ones(len(y), bool)
        for j, v in enumerate(cell):
            if v != "*": obs &= np.array([x is not None for x in X[:, j]])
        a, b = s, n - s; c_ = int(y[obs & ~m].sum()); d_ = int((obs & ~m).sum()) - c_
        p = fisher_exact([[a, b], [c_, d_]])[1]; direction = np.sign(a / n - c_ / max(c_ + d_, 1))
        par_ok = True
        for j, v in enumerate(cell):
            if v == "*": continue
            parent = list(cell); parent[j] = "*"; pm = cell_stats(X, y, parent) & obs if k > 1 else obs
            rest = pm & ~m
            if k > 1:
                pp = fisher_exact([[a, b], [int(y[rest].sum()), int(rest.sum() - y[rest].sum())]], alternative="greater" if direction > 0 else "less")[1]
                if pp >= 0.05: par_ok = False; break
        rows.append(dict(cell=" & ".join("%s=%s" % (DIMS[j], v) for j, v in enumerate(cell) if v != "*"), k=k, n=n, rate=s / n,
                         rest_rate=c_ / max(c_ + d_, 1), p=p, direction=direction, parents_ok=par_ok, _cell=cell))
    R = pd.DataFrame(rows); R["q"] = multipletests(R.p, method="fdr_bh")[1]
    C = R[(R.q < 0.20) & R.parents_ok].copy()
    Xv, yv = res["validation"]; vr = []
    for _, r in C.iterrows():
        cell = r._cell; m = cell_stats(Xv, yv, cell)
        obs = np.ones(len(yv), bool)
        for j, v in enumerate(cell):
            if v != "*": obs &= np.array([x is not None for x in Xv[:, j]])
        n = m.sum()
        if n == 0: vr.append(dict(v_n=0, v_rate=np.nan, v_p=np.nan, v_parents=False)); continue
        a = yv[m].sum(); c_ = yv[obs & ~m].sum(); nn = (obs & ~m).sum()
        pv = fisher_exact([[a, n - a], [c_, nn - c_]], alternative="greater" if r.direction > 0 else "less")[1]
        okp = True
        for j, v in enumerate(cell):
            if v == "*" or r.k == 1: continue
            parent = list(cell); parent[j] = "*"; rest = cell_stats(Xv, yv, parent) & obs & ~m
            if rest.sum() and np.sign(a / n - yv[rest].mean()) != r.direction: okp = False
        vr.append(dict(v_n=int(n), v_rate=a / n, v_p=pv, v_parents=okp))
    C = pd.concat([C.reset_index(drop=True), pd.DataFrame(vr, columns=["v_n", "v_rate", "v_p", "v_parents"])], axis=1)
    C["confirmed"] = (C.v_p < 0.05) & C.v_parents.astype(bool)
    print("   cells tested %d | differ from the rest (q < 0.20) %d | ...and from every parent %d | CONFIRMED in validation %d"
          % (len(R), (R.q < 0.20).sum(), len(C), int(C.confirmed.sum())))
    pd.set_option("display.width", 250)
    if len(C):
        print(C.sort_values(["confirmed", "q"], ascending=[False, True])[["cell", "n", "rate", "rest_rate", "q", "v_n", "v_rate", "v_p", "confirmed"]].round(3).to_string(index=False))
    C.insert(0, "outcome", oc); R.insert(0, "outcome", oc)
    return C.drop(columns="_cell"), R.drop(columns="_cell")


if __name__ == "__main__":
    print("dimensions (by cardinality):", {c: Q.L1[c].nunique() for c in DIMS})
    out = [run(oc) for oc in Q.OUTS]
    pd.concat([o[0] for o in out]).to_csv("buc_interesting_cells.csv", index=False)
    pd.concat([o[1] for o in out]).to_csv("buc_all_iceberg_cells.csv", index=False)
