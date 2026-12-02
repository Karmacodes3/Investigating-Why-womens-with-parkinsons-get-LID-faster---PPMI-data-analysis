"""
SEQUENTIAL PATTERN MINING   (plan fixed 17 Nov 2026, before any pattern was seen)

Per patient, the FIRST occurrence (month resolution) of each event after levodopa start:
  WO   first wearing-off report (4.3/4.4/4.5 > 0)      DK   first dyskinesia report (4.1/4.2 > 0)
  DKs  start of sustained dyskinesia                  EX   first examiner-observed dyskinesia
  LD+  levodopa dose first >= 1.5x initial            LD-  first levodopa cut >= 10%
  AGO  dopamine agonist added    MAOB  MAO-B inhibitor added   COMT  COMT inhibitor added
  AMA  amantadine added          HY3  first Hoehn & Yahr >= 3    COG  first MoCA <= 21
(drugs already active at levodopa start are not 'added')
Mined: all ordered 2- and 3-event sequences with support >= 10% of patients (A strictly
before B; same month counted as a tie). For each ordered pair: share of patients with both
events where A came first, B first, or tied; median gap. Ordering preference tested with a
sign test (ties excluded), BH-FDR, and required in BOTH random halves (same split as the rules).
Interpretation is descriptive: an ordering is not a cause, and drugs added after an event are
often prescribed because of it.
"""
import os, sys, itertools, re, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P, outcome_definitions as A, patterns_items as PB
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

T = pd.read_pickle("pattern_items.pkl"); ids = T.index; ls = PB.D.ls
EV = {}
def put(pt, k, t):
    if pd.notna(t) and t > 0: EV.setdefault(pt, {})[k] = round(t * 12)          # months since levodopa start
# Part IV events
v = A.v.copy()
p4 = P._read("MDS-UPDRS_Part_IV")
for c in ["NP4OFF", "NP4FLCTI", "NP4FLCTX"]:
    p4[c] = pd.to_numeric(p4[c], errors="coerce"); p4.loc[p4[c] > 4, c] = np.nan
p4["dt"] = P._dt(p4.INFODT); p4 = p4[p4.PATNO.isin(ids) & p4.dt.notna()]
p4["t"] = (p4.dt - p4.PATNO.map(ls)).dt.days / 365.25
wo = p4[(p4.t > 0) & ((p4.NP4OFF.fillna(0) > 0) | (p4.NP4FLCTI.fillna(0) > 0) | (p4.NP4FLCTX.fillna(0) > 0))].groupby("PATNO").t.min()
for pt, t in wo.items(): put(pt, "WO", t)
for pt, g in v[v.PATNO.isin(ids)].groupby("PATNO"):
    t, pos = g.t.values, g.pos.values; i = np.where(pos)[0]
    if len(i): put(pt, "DK", t[i[0]])
    j = np.where(pos[:-1] & pos[1:])[0]
    if len(j): put(pt, "DKs", t[j[0]])
x = A.x[A.x.PATNO.isin(ids) & (A.x.dy == 1) & (A.x.t > 0)].groupby("PATNO").t.min()
for pt, t in x.items(): put(pt, "EX", t)
# drugs added after levodopa start
led = PB.led
for k, code in [("agonist", "AGO"), ("maob", "MAOB"), ("comt", "COMT"), ("amantadine", "AMA")]:
    r = led[led[k] & led.start.notna() & led.PATNO.isin(ids)].copy(); r["t"] = (r.start - r.PATNO.map(ls)).dt.days / 365.25
    active = T["with_" + k + "_at_LD"]
    for pt, g in r[r.t > 0.125].groupby("PATNO"):
        if not active.get(pt, False): put(pt, code, g.t.min())
# levodopa dose escalation / cut (monthly)
import landmark as LM
for pt in ids:
    t0 = ls[pt]; base = LM.dose(pt, t0 + pd.Timedelta(days=45))[1] if pt in LM.ent else 0
    if base <= 0: continue
    prev = base; up = down = None
    for m in range(2, 12 * 12):
        d = LM.dose(pt, t0 + pd.DateOffset(months=m))[1]
        if up is None and d >= 1.5 * base: up = m
        if down is None and 0 < d < 0.9 * prev: down = m
        prev = d if d > 0 else prev
    if up: EV.setdefault(pt, {})["LD+"] = up
    if down: EV.setdefault(pt, {})["LD-"] = down
# milestones
p3 = P._read("MDS-UPDRS_Part_III"); p3["NHY"] = pd.to_numeric(p3.NHY, errors="coerce"); p3["dt"] = P._dt(p3.INFODT)
h = p3[p3.PATNO.isin(ids) & (p3.NHY >= 3) & (p3.NHY <= 5)].copy(); h["t"] = (h.dt - h.PATNO.map(ls)).dt.days / 365.25
for pt, t in h[h.t > 0].groupby("PATNO").t.min().items(): put(pt, "HY3", t)
mo = P._read("Montreal_Cognitive_Assessment"); mo["MCATOT"] = pd.to_numeric(mo.MCATOT, errors="coerce"); mo["dt"] = P._dt(mo.INFODT)
c = mo[mo.PATNO.isin(ids) & (mo.MCATOT <= 21)].copy(); c["t"] = (c.dt - c.PATNO.map(ls)).dt.days / 365.25
for pt, t in c[c.t > 0].groupby("PATNO").t.min().items(): put(pt, "COG", t)

E = pd.DataFrame.from_dict(EV, orient="index").reindex(ids)
half = T.half
if __name__ == "__main__":
    n = len(ids); print("patients %d | event frequency:" % n, (E.notna().mean().round(3)).sort_values(ascending=False).to_dict())
    evs = list(E.columns); rows = []
    for a, b in itertools.permutations(evs, 2):
        if a > b: continue
        both = E[a].notna() & E[b].notna()
        if both.mean() < 0.10: continue
        da = E.loc[both, a]; db = E.loc[both, b]
        af, bf, tie = int((da < db).sum()), int((db < da).sum()), int((da == db).sum())
        p = binomtest(af, af + bf).pvalue if af + bf else 1.0
        first, second = (a, b) if af >= bf else (b, a)
        r = dict(pair="%s -> %s" % (first, second), n_both=int(both.sum()), share_both=both.mean(),
                 first_pct=max(af, bf) / both.sum(), second_pct=min(af, bf) / both.sum(), tie_pct=tie / both.sum(),
                 median_gap_months=float(np.median((db - da).abs()[da != db])) if af + bf else np.nan, p=p)
        for hname in ["discovery", "validation"]:
            m = both & (half == hname); x1 = int((E.loc[m, first] < E.loc[m, second]).sum()); x2 = int((E.loc[m, second] < E.loc[m, first]).sum())
            r[hname[:4] + "_first_pct"] = x1 / max(x1 + x2, 1); r[hname[:4] + "_p"] = binomtest(x1, x1 + x2, alternative="greater").pvalue if x1 + x2 else 1
        rows.append(r)
    S = pd.DataFrame(rows); S["q"] = multipletests(S.p, method="fdr_bh")[1]
    S["replicated"] = (S.q < 0.05) & (S.disc_p < 0.05) & (S.vali_p < 0.05)
    pd.set_option("display.width", 250)
    print("\nORDERED PAIRS (support >= 10%; % of patients with both events; ties = same month)")
    print(S.sort_values("first_pct", ascending=False)[["pair", "n_both", "first_pct", "second_pct", "tie_pct", "median_gap_months", "q", "replicated"]].round(3).to_string(index=False))
    S.to_csv("pattern_sequences_pairs.csv", index=False)
    # frequent 3-event sequences (strict order)
    seqs = {}
    for pt, r in E.iterrows():
        e = r.dropna().sort_values()
        for tri in itertools.combinations(e.index, 3):
            if e[tri[0]] < e[tri[1]] < e[tri[2]]: seqs[tri] = seqs.get(tri, 0) + 1
    F = sorted(((k, v_) for k, v_ in seqs.items() if v_ / n >= 0.10), key=lambda z: -z[1])
    print("\nFREQUENT STRICT 3-EVENT SEQUENCES (>= 10% of all patients):")
    for k, v_ in F[:20]: print("  %-22s %3d patients (%.1f%%)" % (" -> ".join(k), v_, 100 * v_ / n))
    E.to_pickle("pattern_event_times.pkl")
