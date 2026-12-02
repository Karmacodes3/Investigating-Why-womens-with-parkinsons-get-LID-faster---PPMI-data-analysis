"""
INCREMENTAL VALUE OF BIOLOGICAL MODALITIES FOR MOTOR COMPLICATIONS IN PD  (v2)
==============================================================================

Design (unchanged from v1):
    benchmark model = baseline clinical variables
    +modality model = benchmark + one biological modality block
    estimand        = delta out-of-fold C-index, bootstrap CI on the DIFFERENCE

CHANGES FROM v1 (16 Nov 2026) -- each is marked [FIX-n] in the code
    FIX-1  Levodopa name pattern missed regional brands and misspellings
           (Dopicar, Nacom, Levocomp, Isicom, "levadopa", "Sinement", ...).
           This moved or removed the TIME ORIGIN for affected patients.
    FIX-2  Baseline covariates fell back to the earliest POST-origin value when
           no pre-origin value existed. Now missing instead (no fallback).
    FIX-3  Bootstrap CI used CV seed 0 only while the point estimate averaged
           all seeds. The CI now averages over the same seeds as the estimate.
           An optional refit bootstrap (refit_boot>0) also captures model-
           fitting variability, which resampling fixed predictions cannot.
    FIX-4  Nigral DTI block added to the loader (it was reported in the
           handover but absent from the script).
    FIX-5  Visits where every item defining an outcome is missing/101 were
           counted as a negative observation. They are now dropped.
    FIX-6  SAA: drop_duplicates kept an arbitrary BL/SC row per patient, losing
           patients whose 24h-assay row came second. Now prefers the 24h row.
           "Inconclusive" is missing, not negative.
    FIX-7  Age is age at the time origin (levodopa start), not at enrolment.
           Weight is the last value on or before the origin, not first-ever.
    FIX-8  COMT-inhibitor / istradefylline rows carry LEDD as text
           ("LD x 0.33") and were silently dropped from dose. Now computed as
           factor x concurrently active levodopa.
    FIX-9  Left truncation flag: patients whose first Part IV assessment is
           more than MAX_ENTRY_GAP years after levodopa start entered
           observation late (prevalent users). `incident_only=True` reruns the
           audit without them as a sensitivity analysis.

The four original bugs are still marked [BUG-n]; numbering follows HANDOVER.md
section 5 (v1 had BUG-4 attached to the wrong line).

Requires: pandas numpy scikit-learn scikit-survival statsmodels
"""

import glob
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

DATA_DIR = os.environ.get("PPMI_DATA_DIR",
                          os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw"))
RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]   # [BUG-4] ridge, penalty chosen by CV; never a fixed lasso path
N_SEEDS = 5
N_BOOT = 1000
MAX_ENTRY_GAP = 1.0        # years; see FIX-9
MARGIN = 0.05              # equivalence margin on delta C. Set 16 Nov 2026 AFTER the first corrected run, from the
                           # synthetic recovery test (smallest gain the design detects reliably). Disclose as post hoc.

# [FIX-1] levodopa-containing products. Bare 'carbidopa' must NOT match:
#         carbidopa monotherapy (Lodosyn) is not levodopa.
LD_PATTERN = re.compile(
    r"lev\w*d\w*p\w*a|levopda|l-?dopa|ledopoda|loevadopa|carb/levo|co-?car\w*dopa|co-?ben\w*dopa|"
    r"sinemet|sinement|sinamet|madopar|rytar[yi]|rytray|stalevo|duo?dopa|dopa pump|"
    r"prolopa|parcopa|inbrija|dopicar|nacom|levocomp|levodop|levopar|isicom|"
    r"dhivy|crexont|numient|vyalev|lecigon|kardopal|sindopa", re.I)
COMBO_PATTERN = re.compile(r"stalevo|levodopa.*entacapone|entacapone.*levodopa", re.I)


def _read(key, required=True):
    hits = sorted(glob.glob(os.path.join(DATA_DIR, "*" + key + "*.csv")))
    if not hits:
        if required:
            sys.exit("MISSING REQUIRED FILE: *%s*.csv" % key)
        print("  [not provided] %s" % key)
        return None
    return pd.read_csv(hits[-1], dtype=str, low_memory=False)


def _dt(s):
    return pd.to_datetime(s, format="%m/%Y", errors="coerce")


# =========================================================================
# PART 1 -- COHORT-SPECIFIC LOADING   (the only part to rewrite per cohort)
# =========================================================================
# Must return (data, blocks, benchmark):
#   data      one row per subject: benchmark columns, time_<oc>/ev_<oc> per
#             outcome, modality columns, and `entry_gap` (years from origin to
#             first outcome assessment)
#   blocks    {modality name: [columns]}
#   benchmark list of benchmark columns actually available

BENCHMARK_FULL = ["female", "age", "np3", "wgt", "mgkg0", "t_to_ld"]


def load_ppmi(verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    st = _read("Participant_Status")
    dm = _read("Demographics")
    led = _read("LEDD_Concomitant_Medication_Log")
    p4 = _read("MDS-UPDRS_Part_IV")
    p3 = _read("MDS-UPDRS_Part_III", required=False)
    vs = _read("Vital_Signs", required=False)
    sb = _read("Quant_SBR", required=False)
    saa = _read("SAA_Biospecimen_Analysis_Results", required=False)
    dti = _read("DTI_Regions_of_Interest", required=False)
    mo = _read("Montreal_Cognitive_Assessment", required=False)
    rb = _read("REM_Sleep_Behavior_Disorder", required=False)
    sc = _read("SCOPA-AUT", required=False)

    # --- cohort ---------------------------------------------------------
    p = st[st.COHORT_DEFINITION == "Parkinson's Disease"].copy()
    never = ["Screen failed", "Declined", "Screen Scheduled", "Pending", "Screened", "Excluded"]
    an = p[~p.ENROLL_STATUS.isin(never)].copy()
    n_enrolled = len(an)
    genetic = ["ENRLLRRK2", "ENRLSNCA", "ENRLGBA", "ENRLPINK1", "ENRLPRKN", "ENRLOTHGV"]
    an = an[~(an[genetic].fillna("0") == "1").any(axis=1)]
    an = an.merge(dm.drop_duplicates("PATNO")[["PATNO", "SEX", "BIRTHDT"]], on="PATNO", how="left")
    an["female"] = np.where(an.SEX.isna(), np.nan, (an.SEX == "0").astype(float))
    an = an.set_index("PATNO")
    say("cohort: PD %d -> enrolled %d -> sporadic %d" % (len(p), n_enrolled, len(an)))

    # --- time origin: levodopa initiation --------------------------------
    led["start"], led["stop"] = _dt(led.STARTDT), _dt(led.STOPDT)
    led["LEDDn"] = pd.to_numeric(led.LEDD, errors="coerce")
    name = led.LEDTRT.fillna("")
    led["is_ld"] = name.str.contains(LD_PATTERN) & ~name.str.fullmatch(r"\s*carbidopa\s*", case=False)
    an["ls"] = led[led.is_ld].groupby("PATNO").start.min()
    an["first_med"] = led.groupby("PATNO").start.min()
    an["t_to_ld"] = (an.ls - an.first_med).dt.days / 365.25
    # [FIX-7] age at the time origin
    birth, enroll = _dt(an.BIRTHDT), _dt(an.ENROLL_DATE)
    age_enroll = pd.to_numeric(an.ENROLL_AGE, errors="coerce")
    an["age"] = ((an.ls - birth).dt.days / 365.25).fillna(age_enroll + (an.ls - enroll).dt.days / 365.25)
    say("        ever on levodopa %d" % an.ls.notna().sum())

    def before_origin(df, cols, datecol="dt"):
        """[FIX-2] last row on or before the time origin; NO post-origin fallback.
        Returns the chosen rows indexed by PATNO and the count that v1 would
        have filled from a post-origin value."""
        d = df[df.PATNO.isin(an.index) & df[datecol].notna()].copy()
        d["t0"] = d.PATNO.map(an.ls)
        d = d[d.t0.notna()]
        pre = d[d[datecol] <= d.t0].sort_values(datecol).groupby("PATNO").tail(1).set_index("PATNO")
        n_post_only = d.PATNO.nunique() - len(pre)
        return pre[cols], n_post_only

    # --- outcomes --------------------------------------------------------
    items = ["NP4WDYSK", "NP4DYSKI", "NP4OFF", "NP4FLCTI", "NP4FLCTX"]
    for c in items:
        p4[c] = pd.to_numeric(p4[c], errors="coerce")
        p4.loc[p4[c] > 4, c] = np.nan            # 101 = not-applicable sentinel, not a score
    p4["dt"] = _dt(p4.INFODT)
    v = p4[p4.PATNO.isin(an.index) & p4.dt.notna()].copy()
    v["t0"] = v.PATNO.map(an.ls)
    v = v[v.t0.notna() & (v.dt >= v.t0)]
    v["t"] = (v.dt - v.t0).dt.days / 365.25

    def survival(name, cols, flag_fn):
        g = v[v[cols].notna().any(axis=1)].sort_values(["PATNO", "t"]).copy()   # [FIX-5]
        g["y"] = flag_fn(g)
        ev = g[g.y].groupby("PATNO").t.first()
        last = g.groupby("PATNO").t.last()
        out = pd.DataFrame({"time_" + name: ev.reindex(last.index).fillna(last),
                            "ev_" + name: last.index.isin(ev.index).astype(int)}, index=last.index)
        return out

    O = survival("dysk", ["NP4WDYSK", "NP4DYSKI"],
                 lambda g: (g.NP4WDYSK.fillna(0) > 0) | (g.NP4DYSKI.fillna(0) > 0))
    O = O.join(survival("dysk_mod", ["NP4WDYSK"], lambda g: g.NP4WDYSK.fillna(0) >= 2), how="outer")
    O = O.join(survival("woff", ["NP4OFF", "NP4FLCTI", "NP4FLCTX"],
                        lambda g: (g.NP4OFF.fillna(0) > 0) | (g.NP4FLCTI.fillna(0) > 0) |
                                  (g.NP4FLCTX.fillna(0) > 0)), how="outer")
    O["entry_gap"] = v.groupby("PATNO").t.min()                                # [FIX-9]

    # --- benchmark covariates -------------------------------------------
    post_only = {}
    if p3 is not None:
        p3["NP3TOT"] = pd.to_numeric(p3.NP3TOT, errors="coerce")
        p3["dt"] = _dt(p3.INFODT)
        off = p3[p3.NP3TOT.notna() & ((p3.PDTRTMNT == "0") | (p3.PDSTATE == "OFF"))]
        r, post_only["np3"] = before_origin(off, ["NP3TOT"])
        an["np3"] = r.NP3TOT
    if vs is not None:
        vs["WGTKG"] = pd.to_numeric(vs.WGTKG, errors="coerce")
        vs.loc[(vs.WGTKG < 30) | (vs.WGTKG > 250), "WGTKG"] = np.nan     # range filter
        vs["dt"] = _dt(vs.INFODT)
        r, post_only["wgt"] = before_origin(vs[vs.WGTKG.notna()], ["WGTKG"])  # [FIX-7]
        an["wgt"] = r.WGTKG

    # [BUG-1] dose = SUM of concurrently active prescription lines, not the
    #         median of lines (median understated dose ~2x).
    # [BUG-2] dose is measured at BASELINE only. Mean over follow-up is
    #         post-origin information -- leakage.
    # [FIX-8] text LEDD "LD x f" = f x concurrently active levodopa.
    led["factor"] = pd.to_numeric(led.LEDD.fillna("").str.extract(r"LD\s*x\s*([0-9.]+)")[0], errors="coerce")
    strength = (pd.to_numeric(led.LEDDSTRMG, errors="coerce") * pd.to_numeric(led.LEDDOSE, errors="coerce") *
                pd.to_numeric(led.LEDDOSFRQ, errors="coerce"))
    combo = led.factor.notna() & name.str.contains(COMBO_PATTERN)
    led["ld_mg"] = np.where(combo, strength, np.where(led.is_ld & led.factor.isna(), led.LEDDn, np.nan))
    led["other_mg"] = np.where(~led.is_ld & led.factor.isna(), led.LEDDn, np.nan)
    entries = {k: g[["start", "stop", "ld_mg", "other_mg", "factor"]].values
               for k, g in led[led.start.notna()].groupby("PATNO")}

    def initial_dose(pt, t0):
        e = entries.get(pt)
        if e is None or pd.isna(t0):
            return np.nan
        mid = t0 + pd.Timedelta(days=45)          # snapshot in the first 3 months
        act = [r for r in e if r[0] <= mid and (pd.isna(r[1]) or r[1] >= mid)]
        ld = np.nansum([r[2] for r in act]) if act else 0.0
        other = np.nansum([r[3] for r in act]) if act else 0.0
        f = max([r[4] for r in act if pd.notna(r[4])], default=0.0)
        s = ld * (1 + f) + other
        return s if s > 0 else np.nan

    an["ledd0"] = [initial_dose(pt, an.ls.get(pt)) for pt in an.index]
    if "wgt" in an:
        an["mgkg0"] = an.ledd0 / an.wgt

    # --- modality blocks -------------------------------------------------
    blocks, frames = {}, []
    if sb is not None:
        sb = sb[(sb.DATSCAN_ANALYZED == "Yes") & (sb.DATSCAN_LIGAND == "123I-DaTscan")].copy()
        SBC = ["PUTAMEN_REF_CWM", "CAUDATE_REF_CWM", "PUTAMEN_L_REF_CWM", "PUTAMEN_R_REF_CWM"]
        for c in SBC:
            sb[c] = pd.to_numeric(sb[c], errors="coerce")
        sb["dt"] = _dt(sb.DATSCAN_DATE)
        DAT, post_only["DaTscan"] = before_origin(sb, SBC)
        DAT["put_min"] = DAT[["PUTAMEN_L_REF_CWM", "PUTAMEN_R_REF_CWM"]].min(axis=1)
        DAT = DAT[["PUTAMEN_REF_CWM", "CAUDATE_REF_CWM", "put_min"]]
        frames.append(DAT); blocks["DaTscan"] = list(DAT.columns)

    if saa is not None:
        # Only the 24h assay panel. PPMI holds two Amprion assays in disjoint
        # columns, confounded with enrolment era and so with outcome. Never pool.
        s = saa[(saa.COHORT == "PD") & (saa.CLINICAL_EVENT.isin(["BL", "SC"]))].copy()
        s["has24"] = s[[c for c in s.columns if c.startswith("Fmax_24h_Rep")]].notna().any(axis=1)
        n_any = s[s.has24].PATNO.nunique()
        n_v1 = s.drop_duplicates("PATNO").has24.sum()
        s = s.sort_values("has24", ascending=False).drop_duplicates("PATNO").set_index("PATNO")  # [FIX-6]
        say("SAA: %d PD patients have a 24h-assay BL/SC row; v1 de-duplication kept %d" % (n_any, n_v1))

        def mean_reps(b):
            cols = [f"{b}_Rep{i}" for i in (1, 2, 3) if f"{b}_Rep{i}" in s.columns]
            return s[cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)

        SAA = pd.DataFrame({k: mean_reps(k) for k in ["Fmax_24h", "TTT_24h", "TSmax_24h", "SLOPEMax_24h"]})
        SAA["saa_pos"] = s.SAA_Status.map({"Positive": 1.0, "Negative": 0.0})
        frames.append(SAA); blocks["SAA"] = list(SAA.columns)

    if dti is not None:                                                     # [FIX-4]
        R = ["ROI%d" % i for i in range(1, 7)]
        for c in R + ["REF1", "REF2"]:
            dti[c] = pd.to_numeric(dti[c], errors="coerce")
        dti["dt"] = _dt(dti.INFODT)
        dti["sn"], dti["ref"] = dti[R].mean(axis=1), dti[["REF1", "REF2"]].mean(axis=1)
        w = dti.pivot_table(index=["PATNO", "dt"], columns="Measure", values=["sn", "ref"]).reset_index()
        w.columns = ["_".join([x for x in c if x]) for c in w.columns]
        w["sn_fa"] = w.sn_FA
        w["sn_md"] = (w.sn_E1 + w.sn_E2 + w.sn_E3) / 3 * 1e3
        w["sn_fa_ratio"] = w.sn_FA / w.ref_FA
        DTI, post_only["DTI"] = before_origin(w, ["sn_fa", "sn_md", "sn_fa_ratio"])
        frames.append(DTI); blocks["Nigral DTI"] = list(DTI.columns)

    if mo is not None and sc is not None:
        def first_before(df, col):
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df["dt"] = _dt(df.INFODT)
            r, n = before_origin(df[df[col].notna()], [col])
            post_only[col] = n
            return r[col]
        SCI = [f"SCAU{i}" for i in range(1, 26) if f"SCAU{i}" in sc.columns]
        for c in SCI:
            sc[c] = pd.to_numeric(sc[c], errors="coerce")
            sc.loc[sc[c] == 9, c] = 0                 # 9 = not applicable
        sc["SCAUTOT"] = sc[SCI].sum(axis=1, min_count=20)
        nm = {"moca": first_before(mo, "MCATOT"), "scau": first_before(sc, "SCAUTOT")}
        label = "Non-motor"
        RBI = ["DRMVIVID", "DRMAGRAC", "DRMNOCTB", "SLPLMBMV", "SLPINJUR", "DRMVERBL",
               "DRMFIGHT", "DRMUMV", "DRMOBJFL", "MVAWAKEN", "DRMREMEM", "SLPDSTRB"]
        if rb is not None and all(c in rb.columns for c in RBI):
            for c in RBI:
                rb[c] = pd.to_numeric(rb[c], errors="coerce")
            rb["RBDTOT"] = rb[RBI].sum(axis=1, min_count=len(RBI))
            nm["rbd"] = first_before(rb, "RBDTOT")
        else:
            label = "NM (no RBD)"
            print("  in-clinic RBDSQ not provided: non-motor block is MoCA + SCOPA-AUT only")
        NM = pd.DataFrame(nm)
        frames.append(NM); blocks[label] = list(NM.columns)

    data = an.join(O)
    for f in frames:
        data = data.join(f)
    for k, n in post_only.items():
        say("no-fallback check: %-8s %4d patients had ONLY post-origin values (v1 used them; now missing)" % (k, n))

    benchmark = [c for c in BENCHMARK_FULL if c in data.columns]
    if benchmark != BENCHMARK_FULL:
        if "ledd0" in data.columns and "mgkg0" not in benchmark:
            benchmark.append("ledd0")
        print("\n" + "!" * 98)
        print("REDUCED BENCHMARK: %s" % ", ".join(benchmark))
        print("Missing: %s. Results are a PIPELINE CHECK, not the paper's analysis."
              % ", ".join(c for c in BENCHMARK_FULL if c not in benchmark))
        print("!" * 98)
    return data, blocks, benchmark


# =========================================================================
# PART 2 -- COHORT-AGNOSTIC ANALYSIS   (do not change between cohorts)
# =========================================================================

OUTCOMES = [("dysk", "Dyskinesia any"),
            ("dysk_mod", "Dyskinesia mod+"),
            ("woff", "Wearing-off")]


def _cidx(e, t, r):
    return concordance_index_censored(e, t, r)[0]


def out_of_fold_risk(X, e, t, seed, groups=None):
    """Nested CV: inner loop selects the ridge penalty, outer loop gives
    out-of-fold risk scores.

    [BUG-3] Imputation and scaling are fitted inside each training fold.
    `groups` keeps duplicated patients (refit bootstrap) in the same fold.
    """
    y = Surv.from_arrays(e, t)
    if groups is None:
        groups = np.arange(len(X))
    ug = np.unique(groups)
    fold_of = dict(zip(ug, np.random.default_rng(seed).permutation(len(ug)) % 5))
    fold = np.array([fold_of[g] for g in groups])
    risk = np.zeros(len(X))

    def fit_predict(tr, te, a):
        imp = SimpleImputer(strategy="median").fit(X[tr])
        sca = StandardScaler().fit(imp.transform(X[tr]))
        m = CoxPHSurvivalAnalysis(alpha=a).fit(sca.transform(imp.transform(X[tr])), y[tr])
        return m.predict(sca.transform(imp.transform(X[te])))

    for k in range(5):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        gtr = groups[tr]
        ugt = np.unique(gtr)
        inner_of = dict(zip(ugt, np.random.default_rng(seed + 1 + k).permutation(len(ugt)) % 3))
        ifold = np.array([inner_of[g] for g in gtr])
        best_score, best_alpha = -1, RIDGE_ALPHAS[0]
        for a in RIDGE_ALPHAS:
            scores = []
            for j in range(3):
                itr, ite = tr[ifold != j], tr[ifold == j]
                try:
                    scores.append(_cidx(e[ite], t[ite], fit_predict(itr, ite, a)))
                except Exception:
                    scores.append(0.5)
            if np.mean(scores) > best_score:
                best_score, best_alpha = np.mean(scores), a
        risk[te] = fit_predict(tr, te, best_alpha)
    return risk


def compare(d, bench, mcols, n_boot=N_BOOT, refit_boot=0, rng=None):
    """Benchmark vs benchmark+modality on identical rows and identical folds."""
    rng = rng or np.random.default_rng(42)
    e, t = d.ev.astype(bool).values, d.time.values
    Xb, Xm = d[bench].values.astype(float), d[bench + mcols].values.astype(float)
    Rb = [out_of_fold_risk(Xb, e, t, s) for s in range(N_SEEDS)]
    Rm = [out_of_fold_risk(Xm, e, t, s) for s in range(N_SEEDS)]
    cb = np.mean([_cidx(e, t, r) for r in Rb])
    cm = np.mean([_cidx(e, t, r) for r in Rm])

    # [FIX-3] every resample is scored on ALL seeds, so the CI describes the
    #         same quantity as the point estimate.
    boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(d), len(d))
        if e[i].sum() < 10:
            continue
        boot.append(np.mean([_cidx(e[i], t[i], Rm[s][i]) - _cidx(e[i], t[i], Rb[s][i])
                             for s in range(N_SEEDS)]))
    boot = np.array(boot)
    out = dict(n=len(d), events=int(e.sum()), bench=cb, mod=cm, delta=cm - cb,
               lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5),
               p=min(1.0, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0))))

    # Optional: resample patients, REFIT both arms (one CV seed per resample,
    # duplicates kept in the same fold). Wider and more honest; slow.
    if refit_boot:
        rb = []
        for b in range(refit_boot):
            i = rng.integers(0, len(d), len(d))
            if e[i].sum() < 10:
                continue
            r0 = out_of_fold_risk(Xb[i], e[i], t[i], b, groups=i)
            r1 = out_of_fold_risk(Xm[i], e[i], t[i], b, groups=i)
            rb.append(_cidx(e[i], t[i], r1) - _cidx(e[i], t[i], r0))
        out["refit_lo"], out["refit_hi"] = np.percentile(rb, [2.5, 97.5])
    return out


def run_audit(data, blocks, benchmark, label="PPMI", incident_only=False, refit_boot=0, min_events=40):
    rng = np.random.default_rng(42)
    results = []
    print("\n" + "=" * 104)
    print("INCREMENTAL VALUE AUDIT -- %s%s" % (label, "  [incident users only]" if incident_only else ""))
    print("benchmark = " + ", ".join(benchmark))
    print("=" * 104)
    print("%-16s %-11s %5s %5s %7s %7s %8s  %-20s %6s" %
          ("outcome", "modality", "n", "ev", "bench", "+mod", "delta", "95% CI", "p"))
    for oc, olab in OUTCOMES:
        for mlab, mcols in blocks.items():
            d = data.copy()
            d["time"], d["ev"] = d["time_" + oc], d["ev_" + oc]
            d = d.dropna(subset=["time", "ev"] + benchmark)
            d = d[d.time > 0]
            if incident_only:
                d = d[d.entry_gap <= MAX_ENTRY_GAP]
            d = d[d[mcols].notna().all(axis=1)]      # same rows in both arms
            if d.ev.sum() < min_events:
                print("%-16s %-11s %5d %5d   insufficient events" % (olab, mlab, len(d), d.ev.sum()))
                continue
            r = compare(d, benchmark, mcols, refit_boot=refit_boot, rng=rng)
            r.update(outcome=olab, modality=mlab)
            results.append(r)
            extra = ("   refit CI %+.3f to %+.3f" % (r["refit_lo"], r["refit_hi"])) if refit_boot else ""
            print("%-16s %-11s %5d %5d %7.3f %7.3f %+8.4f  %+.4f to %+.4f %6.3f%s" %
                  (olab, mlab, r["n"], r["events"], r["bench"], r["mod"], r["delta"], r["lo"], r["hi"], r["p"], extra))
    R = pd.DataFrame(results)
    if len(R):
        R["q"] = multipletests(R.p, method="fdr_bh")[1]
        R["no_gain_ge_margin"] = R.hi < MARGIN
        print("\nBenjamini-Hochberg across %d comparisons (equivalence margin %.2f):" % (len(R), MARGIN))
        for _, r in R.iterrows():
            print("  %-16s %-11s delta=%+.4f  p=%.3f  q=%.3f  %s  gain>=margin excluded: %s" %
                  (r.outcome, r.modality, r.delta, r.p, r.q, "*" if r.q < 0.05 else " ", r.no_gain_ge_margin))
    return R


if __name__ == "__main__":
    data, blocks, benchmark = load_ppmi()
    R = run_audit(data, blocks, benchmark, label="PPMI")
    R.to_csv("incremental_value_results.csv", index=False)
    S = run_audit(data, blocks, benchmark, label="PPMI", incident_only=True)
    S.to_csv("incremental_value_results_incident.csv", index=False)
