"""
PATTERN MINING -- item table   (plan fixed 17 Nov 2026, before any rule was seen)

One row per patient (sporadic PD, ever on levodopa, complete 6-variable benchmark).
Every item is measured ON OR BEFORE levodopa start (+45 days for the regimen), so
no item can be a consequence of the outcome. Continuous variables are cut at
tertiles computed in the DISCOVERY half only. A missing variable gives no item.
Outcome items use fixed horizons; patients censored before the horizon without
the event are not eligible for that outcome.
"""
import os, sys, re, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P
import outcome_definitions as A

data, blocks, bench = P.load_ppmi(verbose=False)
D = data[data[bench].notna().all(axis=1) & data.ls.notna()].copy()
rng = np.random.default_rng(2026)
D["half"] = np.where(rng.random(len(D)) < 0.5, "discovery", "validation")

# regimen at levodopa start (+45 days)
led = P._read("LEDD_Concomitant_Medication_Log")
led["start"], led["stop"] = P._dt(led.STARTDT), P._dt(led.STOPDT)
name = led.LEDTRT.fillna("")
CLASSES = {"agonist": r"pramip|mirap|sifrol|oprymea|ropin|requip|rotig|neupro|nupro|neurpro|piribed|clarium|apomor|aphoor|bromocrip|cabergol|pergol",
           "maob": r"rasag|rasal|rasig|azilec|azilek|selegil|seleg|zelapar|eldepryl|emsam|safinam|xadago",
           "amantadine": r"amant|amand|gocov|symmetrel|pk.?merz|osmolex",
           "comt": r"entac|entcap|comtan|comtess|opicap|ongentys|tolcap|tasmar|stalevo",
           "anticholinergic": r"trihex|artane|benztrop|cogentin|biperid|akineton"}
for k, pat in CLASSES.items():
    led[k] = name.str.contains(pat, case=False)
items = pd.DataFrame(index=D.index)
for k in CLASSES:
    rows = led[led[k] & led.start.notna() & led.PATNO.isin(D.index)]
    on = {}
    for pt, g in rows.groupby("PATNO"):
        mid = D.ls[pt] + pd.Timedelta(days=45)
        on[pt] = bool(((g.start <= mid) & (g.stop.isna() | (g.stop >= mid))).any())
    items["with_" + k + "_at_LD"] = pd.Series(on).reindex(D.index).fillna(False)
items["LD_first_drug"] = D.t_to_ld == 0

# baseline variables to discretise
VARS = {"age": "age", "np3": "OFF UPDRS-III", "wgt": "weight", "mgkg0": "LD mg/kg", "ledd0": "initial LEDD",
        "PUTAMEN_REF_CWM": "putamen SBR", "CAUDATE_REF_CWM": "caudate SBR", "put_min": "min putamen SBR",
        "Fmax_24h": "SAA Fmax", "TTT_24h": "SAA time-to-threshold", "SLOPEMax_24h": "SAA slope",
        "sn_fa": "nigral FA", "sn_md": "nigral MD", "moca": "MoCA", "scau": "SCOPA-AUT", "t_to_ld": "time to LD"}
disc = D[D.half == "discovery"]
for c, lab in VARS.items():
    if c == "t_to_ld":
        items["time to LD >1y"] = D[c] > 1; continue
    q1, q2 = disc[c].quantile([1 / 3, 2 / 3])
    x = D[c]
    items[lab + " low"] = (x <= q1).where(x.notna())
    items[lab + " mid"] = ((x > q1) & (x <= q2)).where(x.notna())
    items[lab + " high"] = (x > q2).where(x.notna())
items["female"] = D.female == 1; items["male"] = D.female == 0
items["SAA negative"] = (D.saa_pos == 0).where(D.saa_pos.notna())
items["MoCA <26"] = (D.moca < 26).where(D.moca.notna())
# which raw variable each item comes from (for 'observed' denominators)
SRC = {}
for col in items.columns:
    SRC[col] = next((c for c, lab in VARS.items() if col.startswith(lab + " ")), None)
SRC.update({"time to LD >1y": "t_to_ld", "LD_first_drug": "t_to_ld", "female": "female", "male": "female",
            "SAA negative": "saa_pos", "MoCA <26": "moca"})
for k in CLASSES: SRC["with_" + k + "_at_LD"] = None

# outcomes at fixed horizons
O = A.O.reindex(D.index)
def horizon(tcol, ecol, h):
    t, e = O[tcol], O[ecol]
    return pd.Series(np.where(t.isna(), np.nan, np.where((e == 1) & (t <= h), 1.0, np.where(t >= h, 0.0, np.nan))), index=D.index)
OUT = pd.DataFrame({"dyskinesia by 3y": horizon("time_any", "ev_any", 3),
                    "sustained dyskinesia by 5y": horizon("time_sustained", "ev_sustained", 5),
                    "moderate+ dyskinesia by 5y": horizon("time_mod", "ev_mod", 5)})
w = D[["time_woff", "ev_woff"]]
OUT["wearing-off by 3y"] = np.where(w.time_woff.isna(), np.nan, np.where((w.ev_woff == 1) & (w.time_woff <= 3), 1.0, np.where(w.time_woff >= 3, 0.0, np.nan)))
D[["half"]].join(items).join(OUT).to_pickle("pattern_items.pkl")
pd.Series(SRC).to_pickle("pattern_item_source.pkl")
D[list(VARS) + ["female", "saa_pos"]].to_pickle("pattern_raw.pkl")
if __name__ == "__main__":
    print("patients %d (discovery %d, validation %d) | items %d" % (len(D), (D.half == "discovery").sum(), (D.half == "validation").sum(), items.shape[1]))
    print("outcome eligibility and rates:"); print(OUT.agg(["count", "mean"]).round(3).T.to_string())
    print("regimen at levodopa start:", items.filter(like="_at_LD").mean().round(3).to_dict())
