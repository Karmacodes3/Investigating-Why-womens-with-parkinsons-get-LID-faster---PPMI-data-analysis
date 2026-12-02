"""
Shared data for AOI and BUC   (plan fixed 17 Nov 2026, before any result was seen)

Same 930 patients and the same discovery / validation split as the association rules.
Every attribute is measured on or before levodopa start. Concept hierarchies use
clinical cut-points fixed in advance (tertiles of the DISCOVERY half where no
clinical cut-point exists). Level 0 = raw value, level 1 = 3-4 groups,
level 2 = 2 groups, level 3 = ANY.
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import patterns_items as PB

D = PB.D; T = pd.read_pickle("pattern_items.pkl")
disc = D[D.half == "discovery"]


def cut(x, edges, labels):
    return pd.cut(x, [-np.inf] + edges + [np.inf], labels=labels, right=False).astype(object).where(x.notna())


q = lambda c: list(disc[c].quantile([1 / 3, 2 / 3]).values)
reg = np.select([T.with_agonist_at_LD & T.with_maob_at_LD, T.with_agonist_at_LD, T.with_maob_at_LD], ["+agonist +MAO-B", "+agonist", "+MAO-B"], "levodopa alone")
first = np.where(D.t_to_ld == 0, "levodopa first", np.where(D.t_to_ld <= 1, "other drug first (<=1y)", "other drug first (>1y)"))
H = {  # attribute: (level-1 Series, level-2 mapping)
    "age": (cut(D.age, [55, 65, 75], ["<55", "55-64", "65-74", "75+"]), {"<55": "<65", "55-64": "<65", "65-74": "65+", "75+": "65+"}),
    "sex": (pd.Series(np.where(D.female == 1, "female", "male"), index=D.index), None),
    "weight": (cut(D.wgt, [60, 75, 90], ["<60kg", "60-74kg", "75-89kg", "90+kg"]), {"<60kg": "<75kg", "60-74kg": "<75kg", "75-89kg": "75+kg", "90+kg": "75+kg"}),
    "LD mg/kg": (cut(D.mgkg0, [3, 5, 7], ["<3", "3-4.9", "5-6.9", "7+"]), {"<3": "<5", "3-4.9": "<5", "5-6.9": "5+", "7+": "5+"}),
    "OFF UPDRS-III": (cut(D.np3, [20, 30, 40], ["<20", "20-29", "30-39", "40+"]), {"<20": "<30", "20-29": "<30", "30-39": "30+", "40+": "30+"}),
    "first drug": (pd.Series(first, index=D.index), {"levodopa first": "levodopa first", "other drug first (<=1y)": "other first", "other drug first (>1y)": "other first"}),
    "regimen at LD": (pd.Series(reg, index=D.index), {"levodopa alone": "monotherapy", "+agonist": "combination", "+MAO-B": "combination", "+agonist +MAO-B": "combination"}),
    "putamen SBR": (cut(D.PUTAMEN_REF_CWM, q("PUTAMEN_REF_CWM"), ["low", "mid", "high"]), {"low": "low", "mid": "not low", "high": "not low"}),
    "SAA": (D.saa_pos.map({1.0: "positive", 0.0: "negative"}), None),
    "MoCA": (cut(D.moca, [21, 26], ["<21", "21-25", "26+"]), {"<21": "<26", "21-25": "<26", "26+": "26+"}),
    "SCOPA-AUT": (cut(D.scau, q("scau"), ["low", "mid", "high"]), {"low": "low", "mid": "not low", "high": "not low"}),
    "nigral FA": (cut(D.sn_fa, q("sn_fa"), ["low", "mid", "high"]), {"low": "low", "mid": "not low", "high": "not low"}),
}
L1 = pd.DataFrame({a: s for a, (s, m) in H.items()})
L2 = pd.DataFrame({a: (s.map(m) if m else s) for a, (s, m) in H.items()})
OUTS = {"dyskinesia by 3y": T["dyskinesia by 3y"], "wearing-off by 3y": T["wearing-off by 3y"], "sustained dyskinesia by 5y": T["sustained dyskinesia by 5y"]}
HALF = D.half
