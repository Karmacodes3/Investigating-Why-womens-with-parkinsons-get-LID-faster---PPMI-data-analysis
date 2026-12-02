"""
ATTRIBUTE-ORIENTED INDUCTION (Han, Cai & Cercone)   (plan fixed 17 Nov 2026)

Target class = outcome yes; contrasting class = outcome no; discovery half.
 1 relevance analysis: uncertainty coefficient U = information gain / class entropy for
   each level-1 attribute; keep U >= 0.01 (at most 6 attributes, most relevant first)
 2 complete cases on the kept attributes
 3 attribute threshold 3: any attribute with > 3 distinct values climbs to level 2
 4 relation threshold 12 generalised tuples per class: while exceeded, the attribute with
   most distinct values (ties: least relevant) climbs one more level (level 2 -> ANY = removed)
 5 prime relation: each generalised tuple with count, t-weight (share of its class) and
   d-weight (share of the tuple that is target class = outcome rate)
 6 discriminant rules: tuples with n >= 15 whose d-weight differs from the rest
   (Fisher, BH-FDR q < 0.20); checked in the VALIDATION half with the same tuple
   (one-sided p < 0.05, same direction)
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aoi_buc_data as Q
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests


def entropy(p):
    p = np.asarray(p, float); p = p[p > 0]; p = p / p.sum(); return -(p * np.log2(p)).sum()


def U(x, y):
    ok = x.notna() & y.notna(); x, y = x[ok], y[ok]
    hy = entropy(y.value_counts()); hyx = sum((x == v).mean() * entropy(y[x == v].value_counts()) for v in x.unique())
    return (hy - hyx) / hy


def run(oc, ATT=12, REL=12):
    y = Q.OUTS[oc]; disc = Q.HALF.index[(Q.HALF == "discovery") & y.notna()]; val = Q.HALF.index[(Q.HALF == "validation") & y.notna()]
    rel = pd.Series({a: U(Q.L1.loc[disc, a], y[disc]) for a in Q.L1.columns}).sort_values(ascending=False)
    cover = Q.L1.loc[disc].notna().mean()
    rel = rel[cover[rel.index] >= 0.5]          # [post hoc] attributes observed in < 50% (nigral FA) cannot be used:
                                                # complete-case restriction on them left 47 patients in the first run
    keep = list(rel[rel >= 0.01].index[:6])
    print("\n" + "=" * 110 + "\nAOI -- %s | discovery n=%d, rate %.2f" % (oc, len(disc), y[disc].mean()))
    print("1. relevance (uncertainty coefficient):", {k: round(v, 4) for k, v in rel.items()})
    print("   kept:", keep)
    level = {a: 1 for a in keep}
    def table(idx):
        G = pd.DataFrame({a: (Q.L1.loc[idx, a] if level[a] == 1 else Q.L2.loc[idx, a]) for a in keep if level[a] < 3})
        return G
    cc = disc[Q.L1.loc[disc, keep].notna().all(axis=1)]
    for a in keep:                                                     # attribute threshold
        if Q.L1.loc[cc, a].nunique() > ATT: level[a] = 2
    while True:                                                        # relation threshold
        G = table(cc); g = G.assign(y=y[cc].values)
        nt = max(len(g[g.y == 1].drop(columns="y").drop_duplicates()), len(g[g.y == 0].drop(columns="y").drop_duplicates()))
        if nt <= REL or G.shape[1] == 0: break
        live = [a for a in keep if level[a] < 3]
        a = sorted(live, key=lambda a: (-G[a].nunique(), rel[a]))[0]
        level[a] += 1 if not (level[a] == 1 and Q.H[a][1] is None) else 2
    att = [a for a in keep if level[a] < 3]
    print("2. complete cases %d | final levels:" % len(cc), {a: ("L%d" % level[a] if level[a] < 3 else "ANY (removed)") for a in keep}, "| tuples per class <= %d" % nt)
    G = table(cc); G["y"] = y[cc].values
    P = G.groupby(att).y.agg(n="size", target="sum").reset_index()
    P["contrast"] = P.n - P.target
    P["t_weight"] = P.target / P.target.sum(); P["c_weight"] = P.contrast / P.contrast.sum(); P["d_weight"] = P.target / P.n
    tot_t, tot_n = P.target.sum(), P.n.sum()
    P["p"] = [fisher_exact([[r.target, r.contrast], [tot_t - r.target, (tot_n - tot_t) - r.contrast]])[1] for _, r in P.iterrows()]
    big = P.n >= 15; P["q"] = np.nan; P.loc[big, "q"] = multipletests(P.loc[big, "p"], method="fdr_bh")[1]
    # validation: same generalised tuples
    cv = val[Q.L1.loc[val, keep].notna().all(axis=1)]; Gv = table(cv); Gv["y"] = y[cv].values
    V = Gv.groupby(att).y.agg(v_n="size", v_target="sum").reset_index()
    P = P.merge(V, on=att, how="left").fillna({"v_n": 0, "v_target": 0})
    vt, vn = V.v_target.sum(), V.v_n.sum()
    vp = []
    for _, r in P.iterrows():
        if r.v_n == 0: vp.append(np.nan); continue
        alt = "greater" if r.d_weight > tot_t / tot_n else "less"
        vp.append(fisher_exact([[r.v_target, r.v_n - r.v_target], [vt - r.v_target, (vn - vt) - (r.v_n - r.v_target)]], alternative=alt)[1])
    P["v_rate"] = P.v_target / P.v_n.replace(0, np.nan); P["v_p"] = vp
    P["confirmed"] = (P.q < 0.20) & (P.v_p < 0.05)
    pd.set_option("display.width", 250)
    print("3. PRIME RELATION (characteristic rule = t-weight; discriminant rule = d-weight vs overall %.2f)" % (tot_t / tot_n))
    cols = att + ["n", "target", "t_weight", "c_weight", "d_weight", "q", "v_n", "v_rate", "v_p", "confirmed"]
    print(P.sort_values("d_weight", ascending=False)[cols].round(3).to_string(index=False))
    P.insert(0, "outcome", oc); return P


if __name__ == "__main__":
    out = pd.concat([run(oc) for oc in Q.OUTS])
    out.to_csv("aoi_prime_relations.csv", index=False)
