# Replicating the LID Sex-Difference Analysis: A to Z

A complete guide to reproducing this study from scratch, written so that someone who has never touched PPMI or survival analysis can follow it end to end.

**Companion documents**
- `LID_statistics_guide.md` — the statistical methods explained in depth
- `LID_full_pipeline.py` — the annotated executable pipeline
- `RNAseq_from_raw_guide.md` — RNA-seq processing from raw FASTQ
- `LID_analysis_plan_v4_FROZEN.md` — the pre-specified plan
- `LID_analysis_plan_v5.md` — plan plus results

---


# PART 0 — WHAT THIS PROJECT IS NOW

**Read this before anything else.** The project changed direction twice, and the
later parts of this guide describe analyses that were tried and withdrawn.

### Current question

> Does adding biological data improve prediction of motor complications in
> Parkinson's disease, over a model using baseline clinical variables alone?

This is a direct response to a published recommendation. Gerraty et al.
(*Front Aging Neurosci* 2023;15:1076657) reviewed **114 machine-learning studies
using PPMI** and wrote:

> "Future work should focus on validating algorithms for combining multiple high
> dimensional modalities and testing whether biological data can improve
> predictions of patient trajectories above baseline clinical scores."

They note the comparison against a clinical-only baseline "is often overlooked,"
and cite Simuni et al. 2016 as the one cautionary precedent: baseline clinical
measures were most predictive, with P-tau and DAT uptake adding nothing above them.

### Current design

| Element | Specification |
|---|---|
| Time origin | First levodopa prescription |
| Benchmark | sex, age, baseline OFF MDS-UPDRS III, weight, initial LEDD/kg, time to levodopa |
| Modality blocks | DaTscan SBR; α-synuclein SAA kinetics; non-motor battery (MoCA/RBDSQ/SCOPA-AUT) |
| Outcomes | any dyskinesia; moderate+ dyskinesia (4.1 ≥ 2); motor fluctuations |
| Model | Ridge Cox, penalty selected by nested CV |
| Metric | Out-of-fold C-index; bootstrap CI on the **difference** between models |
| Correction | Benjamini-Hochberg across all comparisons |

### Current result (PPMI, n ≈ 550–1,050 per comparison)

Nine modality × outcome comparisons. **Nothing survives FDR correction**; all
q ≥ 0.45. Every delta lies within ±0.05 C-index. Benchmarks range 0.58–0.73
depending on outcome and subset.

### Still to do

1. **Combined-modality arm** — Gerraty's sentence asks about *combining* high-dimensional
   modalities; so far each was tested separately.
2. **Multi-model arm** — repeat across model families (RSF, gradient boosting, SVM) so
   the null cannot be dismissed as a property of one linear model.
3. **Additional modalities** — genetics (PRS + candidate variants) and CSF amyloid/tau
   are cheap additions that take the audit from three modalities to five.
4. **External replication** — LuxPARK (advanced disease, Rejko Krüger), ICEBERG
   (Marie Vidailhet), OPDC Discovery, or PDBP via NINDS.

### What was withdrawn

- **The sex-difference elimination study.** The finding is real (HR ≈ 1.40, robust across
  severity thresholds) but established since Hassin-Baer 2011 and restated as settled in
  Endrizzi 2026. Kept as context, not as a contribution. §4.1–4.5 document it.
- **The multi-state / remission analysis.** Dissolved under audit — see §4.6, which is kept
  because the failure is instructive.

### The runnable pipeline

`incremental_value_pipeline.py` implements the current design. It is split into a
cohort-specific loader (PART 1) and a cohort-agnostic analysis (PART 2). To replicate in a
second cohort, write a new loader returning the same columns and leave PART 2 untouched.

---

# PART 0B — THE INCREMENTAL VALUE AUDIT, STEP BY STEP

### Why the benchmark must be fitted properly

The comparison is only as good as the benchmark. A weak benchmark makes any modality look
useful. Three things that weakened ours, each found only after the result looked publishable:

**Do not let regularization silently delete the benchmark.** An elastic-net path with
`alpha_min_ratio=0.1` kept **one variable out of nine** (age). The benchmark was effectively
an age-only model and every modality coefficient was zero, so deltas came out as exactly
0.0000. Use ridge (no variable elimination) or select the penalty by cross-validation —
never a fixed, unexamined path.

**Do not put post-baseline information in the benchmark.** Mean daily LEDD computed over
follow-up correlated 0.185 with follow-up duration — information from after the time origin,
sometimes after the event. The corrected baseline measure (dose active in the first three
months) correlates −0.021.

**Fit imputation and scaling inside the training fold.** Fitting them on the full dataset
leaks test-fold values into the preprocessing.

### Why the bootstrap goes on the difference

Reporting a CI for each model separately and eyeballing the overlap is wrong — the two
models are fitted on the same patients, so their errors are correlated. Resample patients,
recompute both C-indices on the resample, and take the difference within each resample:

```python
for _ in range(N_BOOT):
    i = rng.integers(0, len(d), len(d))
    boot.append(cindex(e[i], t[i], risk_mod[i]) - cindex(e[i], t[i], risk_bench[i]))
lo, hi = np.percentile(boot, [2.5, 97.5])
```

### Why both arms must use identical rows

If the modality model drops patients with missing modality data and the benchmark does not,
the comparison is between different populations. Filter to complete modality data **first**,
then fit both arms on those rows. Note that benchmark C-index then varies by subset — the
SAA subset benchmark was 0.716 against 0.659 for the DaTscan subset, because they are
different populations. Deltas are comparable within a row; benchmarks are not comparable
across rows.

### Expected pitfalls when porting to a new cohort

| Risk | What to check first |
|---|---|
| No Part IV items | Outcome cannot be constructed — stop |
| Medication dates too coarse | Time origin and initial LEDD both fail |
| No body weight | Benchmark must be respecified; say so rather than silently substituting |
| Different UPDRS version | Legacy UPDRS vs MDS-UPDRS are not interchangeable |
| Benchmark collapses | Gabilondo 2026 saw AUC 0.89 → 0.55 on external validation. **Pre-specify how you distinguish "the null replicates" from "nothing predicts anything here."** |

### Pre-specify before looking at the new data

Write down, and timestamp: benchmark variables and their exact definitions; modality blocks;
outcomes; the CV and FDR procedure; and the rule for what counts as replication. After four
corrected analyses in this project, that discipline matters more than usual.

---

# PART 1 — THE BIOLOGY

You cannot make good analytic decisions without understanding what the variables mean. This section defines every term used in the study.

## 1.1 Parkinson's disease

**Parkinson's disease (PD)** is a progressive neurodegenerative disorder. Its defining pathology is loss of **dopaminergic neurons** — neurons that release the neurotransmitter dopamine — in a midbrain structure called the **substantia nigra pars compacta (SNpc)**.

These neurons project to the **striatum**, a large subcortical structure that is the input gateway of the **basal ganglia** (the circuits controlling movement initiation and suppression). This projection is the **nigrostriatal pathway**. Its degeneration is what produces the cardinal motor signs: **bradykinesia** (slowness), **rigidity**, **resting tremor**, and **postural instability**.

The striatum has three parts relevant here:

| Structure | Role | Why it matters for LID |
|---|---|---|
| **Putamen** | Sensorimotor territory | Most affected early in PD; most relevant to dyskinesia |
| **Caudate nucleus** | Associative/cognitive territory | Affected later; relevant to cognitive decline |
| **Nucleus accumbens** (ventral striatum) | Limbic/reward territory | Relatively spared; relevant to impulse control disorders |

PD also involves abnormal aggregation of a protein called **alpha-synuclein** into intracellular inclusions known as **Lewy bodies**. This is why PD is classified as a **synucleinopathy**.

## 1.2 Levodopa

Dopamine cannot cross the blood-brain barrier. **Levodopa (L-DOPA)** is its metabolic precursor and can. Once in the brain it is converted to dopamine by the enzyme **aromatic L-amino acid decarboxylase (AADC)**, also called DOPA decarboxylase.

Levodopa is always given with a **peripheral AADC inhibitor** — **carbidopa** (in Sinemet, Rytary) or **benserazide** (in Madopar, Prolopa). These do not cross the blood-brain barrier, so they block conversion of levodopa to dopamine in the body while allowing it in the brain. This increases the fraction reaching the brain roughly three-fold and reduces nausea.

Other drug classes you will encounter in the medication log:

| Class | Mechanism | Examples |
|---|---|---|
| **Dopamine agonists** | Bind dopamine receptors directly; longer half-life than levodopa | Pramipexole, ropinirole, rotigotine, apomorphine |
| **MAO-B inhibitors** | Block monoamine oxidase B, slowing dopamine breakdown | Rasagiline, selegiline, safinamide |
| **COMT inhibitors** | Block catechol-O-methyltransferase, extending levodopa half-life | Entacapone, opicapone, tolcapone |
| **Amantadine** | NMDA receptor antagonist | The only established anti-dyskinetic drug |
| **Anticholinergics** | Muscarinic antagonists; older, mainly for tremor | Trihexyphenidyl, benztropine |

**Levodopa Equivalent Daily Dose (LEDD)** converts all antiparkinsonian drugs to a common scale expressed as milligrams of immediate-release levodopa. It exists because patients take different combinations, and you need one number for total dopaminergic exposure. PPMI provides it pre-computed. Standard conversion factors come from Tomlinson et al. 2010.

## 1.3 Levodopa-induced dyskinesia (LID)

**Dyskinesia** means involuntary movement. **LID** is involuntary movement caused by chronic levodopa therapy — the central subject of this study.

Three temporal patterns, defined by their relationship to the levodopa dose cycle:

| Type | Timing | Phenomenology |
|---|---|---|
| **Peak-dose (On) dyskinesia** | At highest plasma levodopa | Chorea — flowing, dance-like movements. Most common. |
| **Biphasic dyskinesia** | As levels rise and again as they fall | Ballism (large-amplitude flinging) or dystonia, often in legs |
| **Off-period dystonia** | At lowest plasma levels, often early morning | Painful sustained foot posturing |

Other terms you will meet: **chorea** (irregular flowing movements), **dystonia** (sustained abnormal posture), **ballism** (violent proximal flinging), **athetosis** (slow writhing), **akathisia** (inner restlessness).

**Why LID happens (the accepted framework).** As dopaminergic terminals degenerate, the striatum loses its capacity to buffer dopamine — to store it and release it smoothly. Oral levodopa has a short half-life (around 90 minutes), so dopamine levels in a denervated striatum swing sharply up and down with each dose. This **pulsatile stimulation** drives **maladaptive synaptic plasticity** in the striatum, producing supersensitive dopamine receptor signalling.

Key molecular players, for reading the literature:
- **Medium spiny neurons (MSNs)** — the GABAergic projection neurons making up ~95% of striatal neurons. Split into a **direct pathway** (expressing **D1** receptors, plus substance P and dynorphin, which facilitates movement) and an **indirect pathway** (expressing **D2** receptors and enkephalin, which suppresses movement).
- **D1 receptor supersensitivity** in direct-pathway MSNs is considered central to LID.
- **DARPP-32** (gene `PPP1R1B`) — a signalling hub downstream of D1.
- **ERK1/2** (`MAPK3`/`MAPK1`) — kinases abnormally phosphorylated in dyskinetic striatum.
- **ΔFosB** — a stable transcription factor that accumulates in dyskinetic MSNs and is a molecular marker of LID.
- **Serotonergic false transmission** — serotonin neurons can take up levodopa and release dopamine without the feedback control dopaminergic terminals have, worsening the swings.

## 1.4 Measurement instruments

**MDS-UPDRS** — Movement Disorder Society Unified Parkinson's Disease Rating Scale. Four parts:

| Part | Content | Use here |
|---|---|---|
| I | Non-motor experiences of daily living | Not used |
| II | Motor experiences of daily living (patient-reported) | Optional covariate |
| III | **Motor examination** (clinician-rated, 0–132) | Baseline severity covariate |
| IV | **Motor complications** | **The outcome** |

Part IV contains **two distinct complications**, and this matters:

| Item | Variable | Measures | Complication |
|---|---|---|---|
| 4.1 | `NP4WDYSK` | Time spent with dyskinesia, past week | **Dyskinesia** |
| 4.2 | `NP4DYSKI` | Functional impact of dyskinesia | **Dyskinesia** |
| 4.3 | `NP4OFF` | Time spent in the OFF state | **Wearing-off** |
| 4.4 | `NP4FLCTI` | Functional impact of fluctuations | **Wearing-off** |
| 4.5 | `NP4FLCTX` | Complexity of motor fluctuations | **Wearing-off** |
| 4.6 | `NP4DYSTN` | Painful OFF-state dystonia | Wearing-off (dystonic) |

**Why the distinction is analytically useful.** Both complications arise from the same short half-life and the same pulsatile exposure, but their mechanisms are thought to differ. **Wearing-off is largely pharmacokinetic** — the drug runs out before the next dose. **Dyskinesia is pharmacodynamic** — maladaptive striatal plasticity in response to fluctuating stimulation.

That difference makes wearing-off a natural comparison outcome (see §4.5).
Part IV is administered **only to treated patients** — a de novo untreated patient has no Part IV data. This constrains cohort definition.

**Important:** Part III is recorded in **ON** state (on medication) and **OFF** state (after overnight withdrawal). For a baseline severity covariate you want OFF or untreated; mixing states introduces treatment effects into what should be a disease-severity measure.

**Hoehn & Yahr (H&Y)** — a 1–5 disease stage scale. Stage 1 unilateral, 2 bilateral without balance impairment, 3 with postural instability, 4 severe but ambulant, 5 wheelchair-bound.

**Other scales in PPMI:**
- **MoCA** — Montreal Cognitive Assessment, 0–30, cognitive screen
- **RBDSQ** — REM Sleep Behaviour Disorder Screening Questionnaire
- **SCOPA-AUT** — autonomic dysfunction scale
- **UPSIT** — smell identification test

## 1.5 DaTscan and striatal binding ratios

**DaTscan** is **SPECT** (single-photon emission computed tomography) imaging using the radioligand **¹²³I-ioflupane**, also called **FP-CIT**. The ligand binds the **dopamine transporter (DAT)** — a protein on presynaptic dopaminergic terminals that reuptakes dopamine from the synapse.

Because DAT sits on the terminals, DaTscan signal is a proxy for **how many dopaminergic terminals remain**. Less signal means more denervation.

**Specific Binding Ratio (SBR)** is the quantification:

```
SBR = (uptake in target region − uptake in reference region) / uptake in reference region
```

The reference region is a place with negligible DAT — usually occipital cortex or cerebellum — representing non-specific binding. PPMI's core lab (Xing) computes SBR for left and right caudate and putamen.

Lower SBR = more denervation. PD patients typically show asymmetric loss, worse in the putamen contralateral to the more affected side.

**Caveat that matters for your covariates:** several drugs affect DAT binding and can confound SBR — notably some antidepressants (SSRIs, SNRIs, bupropion), stimulants, and cocaine. This is why psychiatric medication use is a pre-specified covariate.

## 1.6 Alpha-synuclein seed amplification assay (SAA)

The **SAA** (also called RT-QuIC, real-time quaking-induced conversion) detects misfolded alpha-synuclein in cerebrospinal fluid.

**How it works.** Normal alpha-synuclein monomer is added to the sample along with a fluorescent dye (thioflavin T) that binds amyloid structures. If misfolded **seeds** are present in the patient's CSF, they template the normal protein into aggregates, which bind the dye, and fluorescence rises. Shaking cycles fragment aggregates to create more seeding surfaces, amplifying the signal exponentially.

**Kinetic parameters** — these are the shape of that fluorescence curve:

| Parameter | Meaning |
|---|---|
| **Fmax** | Maximum fluorescence reached |
| **TTT** (time to threshold) | Hours until fluorescence crosses a set threshold |
| **T50** | Hours to reach half-maximal fluorescence |
| **TSmax** | Time to maximum slope |
| **SLOPEmax / SLOPE** | Steepest rate of rise |
| **AUC** | Area under the fluorescence curve |

Shorter TTT and T50, and steeper slope, mean more seeding activity — interpreted as greater aggregation propensity.

**Critical practical warning.** PPMI's SAA file contains **two different Amprion assay protocols** (a 24-hour and a longer version). They populate entirely different columns and produce non-comparable values. The assay used correlates with run date, which correlates with when the patient enrolled, which correlates with outcome. **Never pool raw kinetic values across assays.** Analyse within assay and use the second as replication.

## 1.7 Biological staging

**NSD-ISS** — Neuronal Synuclein Disease Integrated Staging System (Simuni et al. 2024). Stages the disease biologically rather than clinically, using:
- **S** — synuclein status (SAA positive/negative)
- **D** — dopaminergic deficit (DaTscan)
- **G** — pathogenic genetic variant (SNCA, LRRK2, GBA)
- plus clinical signs and functional impairment

Stages 0–6. It's contested (Espay and colleagues have published rebuttals), and in a cohort of diagnosed PD patients on levodopa it has little variance — nearly everyone is SAA-positive and DAT-deficient. **This study does not use it**, for exactly that reason.

## 1.8 Genetics terms

- **SNCA** — encodes alpha-synuclein. Multiplications and point mutations cause autosomal dominant PD.
- **LRRK2** — leucine-rich repeat kinase 2. The G2019S variant is the commonest genetic cause of PD; penetrance is incomplete.
- **GBA1** — glucocerebrosidase. Heterozygous variants are the commonest genetic risk factor; associated with faster cognitive decline.
- **PRKN**, **PINK1** — autosomal recessive, typically young-onset.
- **COMT Val158Met** (rs4680) — a functional polymorphism altering enzyme activity, relevant to levodopa metabolism.
- **ANKK1/DRD2 Taq1A** (rs1800497) — associated with D2 receptor density; studied in LID.
- **BDNF Val66Met** (rs6265) — brain-derived neurotrophic factor variant studied in LID onset timing.

PPMI enrols **genetic sub-cohorts** — people recruited specifically because they carry LRRK2, GBA or SNCA variants. These are flagged in Participant Status (`ENRLLRRK2`, `ENRLGBA`, `ENRLSNCA`). **Exclude them from a sporadic-PD analysis**; their disease trajectories differ.

## 1.9 Pharmacokinetic terms

Essential for understanding the candidate A argument:

| Term | Meaning |
|---|---|
| **AUC** | Area under the plasma concentration-time curve — total drug exposure |
| **Cmax** | Peak plasma concentration |
| **tmax** | Time to peak |
| **t½** | Elimination half-life |
| **Clearance (CL)** | Volume of plasma cleared of drug per unit time |
| **Bioavailability** | Fraction of administered dose reaching systemic circulation |

**The key published finding:** women show higher levodopa AUC per mg/kg than men (Kumagai 2014; Martinelli 2003), driven by **reduced oral clearance** rather than body weight. Martinelli found the difference independent of body weight and proposed sex differences in COMT activity as a mechanism.

**Why this matters:** normalizing dose to body weight (mg/kg) does **not** equalize exposure. This is a real limitation of any dose-based adjustment and must be stated.

---

# PART 2 — DATA ACQUISITION

## 2.1 Getting PPMI access

1. Go to **ppmi-info.org** and register for an account.
2. Complete the **Data Use Agreement**. Approval typically takes a few days.
3. Data lives at the **LONI Image and Data Archive (IDA)**, `ida.loni.usc.edu`.
4. Navigate to **Download → Study Data**.

PPMI uses a **tiered access** system. Most clinical and biomarker tables are openly available with an account. Some require Data Access Committee approval. Digital health technology (wearable) data needs a separate request form.

**Two critical habits:**
- Raw tables are **updated daily and explicitly not curated**. Record your exact download date and freeze a local copy. Every published PPMI paper cites a pull date.
- Download the **Data Dictionary** and **Code List** first. Variable names shift between releases and sentinel codes are documented only there.

## 2.2 Files required

**Spine (defines who is in the study)**

| File | Contains |
|---|---|
| Participant Status | Cohort assignment, enrollment status, genetic sub-cohort flags |
| Demographics | Sex (0=Female, 1=Male), birth date |
| PD Diagnosis History | Diagnosis date, symptom onset date |
| Primary Clinical Diagnosis | Catches re-diagnosis during follow-up |

**Outcome**

| File | Contains |
|---|---|
| MDS-UPDRS Part IV (Motor Complications) | `NP4WDYSK`, `NP4DYSKI` — the dyskinesia items |

**Exposure and covariates**

| File | Contains |
|---|---|
| LEDD Concomitant Medication Log | PD drugs only, with LEDD pre-computed, start/stop dates |
| Concomitant Medication Log | **All** medications — antidepressants, antihypertensives, HRT |
| MDS-UPDRS Part III | Motor exam, with `PDSTATE` (ON/OFF) and `PDTRTMNT` |
| Vital Signs | Height, weight, blood pressure |
| Medical Conditions Log | Comorbidities |

**Biomarkers**

| File | Contains |
|---|---|
| Xing Core Lab - Quant SBR | Striatal binding ratios. **This is the one with the numbers.** |
| Xing Core Lab - DATSCAN acquisition metadata | Scan dates |
| SAA Biospecimen Analysis Results | SAA status plus full kinetic panel |
| Current Biospecimen Analysis Results | Aβ42, t-tau, p-tau |

**Non-motor (for the positive control)**

MoCA, RBDSQ, SCOPA-AUT.

**Traps to avoid:**
- **"Dopamine Imaging"** is the scan *administration log* — it has no SBR values. You want **Xing Core Lab - Quant SBR**.
- **"Kinetic data for SAA Results"** contains only positive/detected samples with no negatives. Useless for case-control. Use **SAA Biospecimen Analysis Results**.
- **Gene median TPM** files give one value per tissue — no per-sample data, so no stratification possible.
- The **Curated Data Cut** is a harmonized, analysis-ready bundle. Try it first; it may cover most of the above.

## 2.3 Merge keys

Everything joins on **`PATNO`** (patient number) and **`EVENT_ID`** (visit identifier: `SC` screening, `BL` baseline, `V01`–`V20` follow-ups, `R##` remote visits).

Dates are in `MM/YYYY` format in the `INFODT` column.

---

# PART 3 — BUILDING THE COHORT

## 3.1 The logic

Each exclusion has a reason. Understanding them is more important than copying them.

```
All PPMI participants                                    9,126
  → Cohort = "Parkinson's Disease"                       2,230
  → Ever enrolled (drop screen-failed, declined,
    excluded, pending)                                   1,713
  → Sporadic only (drop genetic sub-cohort carriers)     1,359
  → Ever initiated levodopa                              1,131
  → ≥1 Part IV assessment after initiation,
    follow-up > 0                                        1,098   ← analysis cohort
```

**Why drop screen failures.** They were never enrolled and have no follow-up. Including them inflates the denominator with people who could never have had an outcome.

**Why drop genetic carriers.** LRRK2 and GBA carriers have different DAT trajectories and different SAA behaviour. Mixing them into a sporadic analysis introduces heterogeneity. Keep them for a sensitivity analysis.

**Why drop never-levodopa patients.** LID is *levodopa-induced*. Someone never exposed cannot develop it. They are unexposed, not resistant. This is the single most important exclusion and the easiest to get wrong.

## 3.2 The time origin — the most consequential decision

Survival analysis needs a **time zero** at which everyone is clinically equivalent.

| Candidate origin | Problem |
|---|---|
| Enrollment | Arbitrary; reflects recruitment, not disease |
| PD diagnosis | Patients start levodopa at widely varying intervals after |
| **Levodopa initiation** | **Correct** — the exposure that causes the outcome |

Switching from enrollment to levodopa initiation changed the sex hazard ratio from 1.32 to 1.52 in this data, not because the data changed but because the clock became meaningful.

Find it by searching the LEDD log for levodopa-containing preparations and taking the earliest start date:

```python
LEVODOPA = re.compile(
    r"levodopa|sinemet|madopar|rytary|stalevo|duopa|l-dopa|ldopa|"
    r"prolopa|parcopa|inbrija", re.I)
ldopa_start = (ledd[ledd.LEDTRT.fillna("").str.contains(LEVODOPA)]
               .groupby("PATNO").start.min())
```

Check the unmatched drug names in your own download before trusting this regex — brand names vary by country and release.

## 3.3 The outcome

**Event** = first assessment at which `NP4WDYSK > 0` or `NP4DYSKI > 0`.

**Critical:** PPMI uses **101** as a sentinel for not-applicable. Read as a number it becomes a score of 101. Always convert:

```python
for c in ["NP4WDYSK", "NP4DYSKI"]:
    p4[c] = pd.to_numeric(p4[c], errors="coerce")
    p4.loc[p4[c] > 4, c] = np.nan     # 101 → missing
```

**Censoring** = last Part IV assessment on or after the time origin, for those without an event. These people are not "no" — they are *unfinished*, and survival analysis uses their partial information.

## 3.4 Interval censoring — the refinement

Part IV is administered roughly annually. You never observe the moment dyskinesia begins, only that it appeared **between** the last negative visit and the first positive one.

Treating the positive visit date as the event time is standard practice and biases onset later. In this data, the median interval width was 0.59 years and the maximum 5.25. Handling it correctly moved the fully adjusted HR from 1.30 to 1.39 — the naive approach was *attenuating* the effect.

Build it as:

```python
# L = last known dyskinesia-free time, R = first observed positive
# right-censored: L = last visit, R = infinity
idx = np.where(dyskinesia_flags)[0]
if len(idx):
    i = idx[0]
    L = times[i-1] if i > 0 else 0.0
    R = times[i]
else:
    L, R = times[-1], np.inf
```

---

# PART 4 — THE ANALYSIS (sex-difference study: context, withdrawn as a contribution)

Full statistical explanation is in `LID_statistics_guide.md`. This is the sequence and reasoning.

## 4.1 Time-varying exposure

Levodopa dose changes over time. Using "peak LEDD" or "baseline weight" discards the exposure history, which is precisely what candidate A concerns.

Expand each patient into 3-month intervals, computing active LEDD and last-observed weight at each interval midpoint. 1,098 patients become 11,831 interval rows. Fit with `CoxTimeVaryingFitter`.

## 4.2 The elimination sequence

Fit the sex effect, then add each candidate explanation and watch whether the hazard ratio moves toward 1.0.

| Model | Sex HR | 95% CI |
|---|---|---|
| Sex + age + UPDRS-III | 1.309 | 1.083–1.581 |
| + LEDD(t) | 1.351 | 1.117–1.635 |
| + mg/kg(t) | 1.308 | 1.082–1.581 |
| + putaminal SBR | 1.311 | 1.065–1.613 |
| + both | 1.301 | 1.057–1.602 |
| Interval-censored, full | **1.394** | 1.102–1.763 |

**Reasoning:** if women developed LID faster *because* of higher weight-normalized dose, then holding mg/kg constant should shrink the effect. It didn't.

**The crucial caveat:** attenuation is not mediation, and non-attenuation is not proof of independence. mg/kg is a proxy for exposure, not a measurement of it. Published pharmacokinetic work shows women achieve higher AUC per kg **independent of body weight** (Martinelli 2003) — a clearance difference, not a body-size difference, so no dose-based adjustment can remove it. You cannot fully exclude pharmacokinetics without plasma levels. §4.5 describes an indirect test, which in this study came back equivocal.

## 4.3 Prerequisite checks

Before adjusting for a candidate, check whether its precondition holds:

- **Candidate B requires women to have more denervation.** They have higher binding — caudate SBR 0.839 vs 0.729, d = +0.34, p = 2×10⁻⁶. The candidate fails before adjustment. **But check a disease-free comparison group before interpreting this.** In 336 healthy controls the same sex difference is present and *larger* (putamen d=+0.81 vs +0.15 in PD). The difference is constitutional, not PD-related — see §4.8.
- **Co-medication as confounder requires differential prescribing.** It was identical by sex across every class.
- **Vascular risk as explanation requires women to have more.** They have less on every measure.

This is faster and more informative than jumping straight to adjusted models.

## 4.4 Methodological controls

**Positive control.** Run the identical pipeline against a target the data is known to support. If it works and your real target fails, the barrier is the target, not the pipeline.

**The trap:** the control target must not be derived from your predictor variables. Two failed attempts here:
- Median split on UPDRS-III slope → AUROC 0.55 (noisy target)
- K-means clusters of UPDRS-III trajectories → 0.746 full but 0.582 without UPDRS-III (circular)
- **Non-motor burden from MoCA + RBDSQ + SCOPA-AUT → 0.653 full, 0.632 ablated. Valid.**

The **ablation test** detects circularity: remove the suspect feature and see how much performance drops. A drop of 0.02 is fine; 0.16 means the target is predicting itself.

**Outcome fidelity.** Quantify the instrument before blaming the model: floor rate (76.7% for item 4.1), adjacent-visit reversion (25%), item agreement. If a quarter of positive assessments revert, that caps achievable AUROC regardless of predictors.

**Benchmark comparison.** A trivial clinical model your sophisticated model must beat, with a bootstrap CI on the *difference*. The benchmark must be regularized and its C-index must exceed 0.5, or the comparison is void.

**E-value.** Quantifies how strong an unmeasured confounder would need to be to explain away the result. Here: 1.54–1.64 for the point estimate, 1.20–1.28 at the confidence bound. Modest — report it honestly.

## 4.5 Comparison outcomes as a discriminating test

When a candidate explanation cannot be measured directly, a second outcome that shares the exposure but differs in mechanism can sometimes discriminate between hypotheses. This is Lin & Grewal's logic — run the identical analysis on a target where you know what to expect — applied to a mechanistic rather than a methodological question.

**The reasoning here.** Candidate A (pharmacokinetic) could not be excluded, because PPMI has no plasma levodopa levels and published work shows women achieve higher AUC per kilogram independent of body weight. But if the sex difference is purely pharmacokinetic, it should affect **both** motor complications — higher exposure with faster clearance should produce earlier wearing-off as well as earlier dyskinesia. If instead the effect is confined to dyskinesia, that argues for a striatal-response mechanism.

**Implementation.** Build two time-to-event outcomes on the same cohort with the same time origin and the same covariates:
- Dyskinesia: first visit with item 4.1 or 4.2 above zero
- Wearing-off: first visit with item 4.3, 4.4 or 4.5 above zero

**Testing the difference correctly.** The two outcomes occur in the same patients and are strongly correlated (332 of 362 dyskinesia cases also had wearing-off). A naive z-test treating the two hazard ratios as independent overstates the standard errors and is conservative in the wrong direction.

Use a **paired patient-level bootstrap** instead — resample patients, carrying both outcomes together, and refit both models on each resample. This preserves the within-patient correlation:

```python
def loghr(d, outcome):
    x = d[[f"time_{outcome}", f"event_{outcome}"] + COLS].copy()
    x.columns = ["time", "event"] + COLS
    return CoxPHFitter(penalizer=0.05).fit(x, "time", "event").summary.loc["female", "coef"]

obs = loghr(base, "D") - loghr(base, "W")
rng, diffs = np.random.default_rng(42), []
for _ in range(1000):
    idx = rng.integers(0, len(base), len(base))      # resample PATIENTS
    b = base.iloc[idx]                               # both outcomes travel together
    diffs.append(loghr(b, "D") - loghr(b, "W"))
lo, hi = np.percentile(diffs, [2.5, 97.5])
```

**Result obtained in this study** (n = 1,035; 353 dyskinesia events, 657 wearing-off events):

| Model | Dyskinesia HR | Wearing-off HR |
|---|---|---|
| Sex alone | 1.456 (1.19–1.78) | 1.209 (1.04–1.41) |
| + age at onset | 1.413 (1.16–1.73) | 1.182 (1.02–1.37) |
| + UPDRS-III | 1.376 (1.12–1.69) | 1.153 (0.99–1.34) |
| **+ mg/kg (full)** | **1.383 (1.13–1.69)** | **1.152 (0.99–1.35)** |

Paired bootstrap on the difference: **HR ratio 1.200, 95% CI 0.959–1.480, p = 0.114.**

**Interpretation — and the honest reading.** The sex effect is consistently larger for dyskinesia, by about 20% on the hazard scale, across every specification. Wearing-off loses significance once motor severity is included; dyskinesia does not.

**But the difference is not statistically significant, so dyskinesia-specificity cannot be claimed.** Women develop *both* complications faster. That is more consistent with a shared mechanism — which includes pharmacokinetics — than with a plasticity-specific one.

**The general lesson.** A discriminating test can come back equivocal, and that is the test working rather than failing. Reporting it honestly is what prevents a mechanistic claim that would not survive review. Design such a test *before* you need it to rescue a conclusion, and pre-specify how you will interpret each possible outcome.


## 4.6 Multi-state modelling: when the outcome may not be absorbing

### The idea, and how it failed here

Standard survival analysis assumes the event is **absorbing** — once it happens, it has happened. The LID literature treats dyskinesia this way.

The outcome fidelity check (§4.4) found that **25% of positive dyskinesia assessments reverted to zero at the next visit**. That invites a reframe: model dyskinesia as a state you can enter *and leave*, and ask whether risk factors act differently on each transition.

We did this. It produced an attractive result. **Then an audit destroyed it.** Both halves are worth learning from, so this section documents the method *and* the failure.

### The model

A continuous-time multi-state Markov model with panel (intermittently observed) data:

```
1 = dyskinesia-free     2 = dyskinetic     3 = dead (absorbing)
```

with transition intensities q12 (onset), q21 (remission), q13 and q23 (mortality).

Methodological precedent: **Liang et al. 2026 (*iScience* 29:116438)**, who applied this to post-stroke depression with separate predictors of deterioration and recovery. Not a novel method — cite the precedent.

Distinguish it from three other things in PD that share vocabulary:
- **Hauser-diary transitions** — OFF / good ON / ON-with-dyskinesia, hours, within a dosing cycle
- **The 2018 Markov transitional-probability paper** — the same diary states, used for missing-data imputation
- **dFNC "states" with "dwell times"** — fMRI connectivity patterns lasting seconds within a scan

### Building the panel data

```python
rows = []
for pt, g in part4.groupby("PATNO"):
    t0 = levodopa_start[pt]
    g = g[g.dt >= t0].sort_values("dt")
    if len(g) < 2:                      # need ≥2 observations to see a transition
        continue
    t = ((g.dt - t0).dt.days / 365.25).values
    s = np.where((g.NP4WDYSK.fillna(0) > 0) | (g.NP4DYSKI.fillna(0) > 0), 2, 1)
    for ti, si in zip(t, s):
        rows.append((pt, ti, si, female[pt], age_onset[pt]))
# append death in state 3 where a date exists and postdates the last visit
```

### The likelihood

With panel data you never see the transition, only the state at each visit. The likelihood uses transition probabilities over the observed gap, from the matrix exponential of the intensity matrix:

```
      ┌ −(q12+q13)    q12         q13 ┐
 Q =  │     q21   −(q21+q23)      q23 │      P(t) = exp(Q·t)
      └      0          0           0 ┘
```

```python
from scipy.linalg import expm

def neg_loglik(par):
    q12, q21, q13, q23 = intensities_from(par, X)     # each = exp(linear predictor)
    ll = 0.0
    for a, b, d, i12, i21, i13, i23 in zip(s0, s1, dt, q12, q21, q13, q23):
        Q = np.array([[-(i12+i13), i12, i13],
                      [i21, -(i21+i23), i23],
                      [0, 0, 0]])
        ll += np.log(max(expm(Q*d)[a, b], 1e-300))
    return -ll
```

For the **two-state** case there is a closed form — far faster, use it for sensitivity analyses:

```python
def transprob(q12, q21, dt):
    s = q12 + q21; e = np.exp(-s*dt)
    return ((q21+q12*e)/s, q12*(1-e)/s, q21*(1-e)/s, (q12+q21*e)/s)
```

Covariates enter on the log scale, so `exp(β)` is a hazard ratio for that specific transition. SEs from the numerical Hessian (`numdifftools`). In R, `msm` does all of this.

### What we found, and what it actually was

**Initial result** (895 subjects, 4,936 transition pairs): 485 onsets, 292 remissions. Female sex raised onset intensity (HR 1.33, 1.09–1.62, p = 0.005) but not remission (HR 0.90, p = 0.42). Likelihood ratio tests supported sex on onset (p = 0.001) and not remission (p = 0.42). Age acted in **opposite directions** on the two transitions. Three sensitivity analyses passed, including competing risks.

It looked like a clean, novel finding: *sex acts on entry, not exit.*

**Then we audited what a "remission" actually was.** This is the step that should have come first.

| Audit question | Answer |
|---|---|
| Score at the last positive visit before remission? | **86% were exactly 1** on item 4.1 (dyskinesia <25% of waking day) |
| Functional impact at that visit? | **67% had zero** (item 4.2 = 0) |
| Did the remission last? | **59% relapsed** within observation; 36% lasted one visit |
| How many patients oscillate? | **33%** of ever-dyskinetic patients had ≥3 state changes |
| What do *onset* transitions look like? | Same profile — **84% enter at score 1**, 65% with no functional impact |
| Under the strict threshold (4.1 ≥ 2), what were the "remissions"? | **75% only dropped to 1** — still dyskinetic under the original definition |
| Durable remission (4.1 ≥ 2 → both items 0, sustained ≥2 visits)? | **16 patients of 146** who ever reached that severity |

The two-state model was largely tracking **movement across a low detection threshold**, not entry into and exit from a clinically meaningful condition. The entry/exit asymmetry could not carry interpretive weight, because the remission transition was substantially measurement variability — and finding no sex effect on a noise-dominated transition is uninformative.

The strict-threshold "sensitivity analysis" that appeared to *strengthen* the result had not been inspected: it was measuring severity fluctuation (2→1), not remission.

### What survived

Re-testing the sex effect on **time to first dyskinesia** across severity definitions:

| Outcome definition | n | Events | Female HR | 95% CI | p |
|---|---|---|---|---|---|
| Any dyskinesia (4.1 or 4.2 > 0) | 1,055 | 360 | 1.401 | 1.131–1.736 | 0.002 |
| Moderate or worse (4.1 ≥ 2) | 1,057 | 148 | 1.400 | 1.005–1.950 | 0.047 |
| Disabling (4.2 > 0) | 1,056 | 230 | 1.397 | 1.070–1.824 | 0.014 |

Essentially identical across all three. **This is stronger evidence than the original analysis**, because it shows the effect is not an artefact of counting trivial scores.

### The transferable lessons

1. **Before modelling transitions, print the raw values that define them.** One `value_counts()` on the score at each transition would have caught this in five minutes.
2. **A sensitivity analysis you did not inspect is not a sensitivity analysis.** We reported that a strict threshold strengthened the finding without checking what the strict-threshold transitions were.
3. **Check durability.** If an event reverts and recurs repeatedly in the same person, it is probably a threshold crossing, not a state change.
4. **Test the same question a different way.** The severity-stratified survival analysis was the check that salvaged something real.
5. **An attractive result deserves more scrutiny than an unattractive one**, not less. Every sensitivity analysis we ran initially was one that could only confirm.

---

## 4.7 Testing whether the ceiling is the model or the measurement

### The question

When prediction performs poorly, there are two explanations: the model is inadequate, or the data lacks signal. Most papers assume the first and try harder models. The decisive design is **Lin & Grewal's** (*npj Digit Med* 2026): run many model families, then use synthetic data at known signal levels to show the pipeline *can* recover signal when it exists.

> **PROVISIONAL — read before using anything in this section.** The paradigm sweep and the synthetic recovery below were run **before** the bug fixes documented in Part 0B and `HANDOVER.md` §5. The penalized Cox in both used `alpha_min_ratio=0.1`, which reduced it to an age-only model; the dose feature was median-of-lines and follow-up-derived; and imputation was fitted outside the CV folds. The "5-variable benchmark beat every model" statement is therefore unsupported. The synthetic experiment is also circular for the question it is used to answer: outcomes were generated from a linear proportional-hazards model, so linear Cox is correctly specified by construction. It shows the pipeline recovers *linear* signal, not that non-linear models cannot help. Both must be rerun with the corrected pipeline (ridge Cox, nested tuning, in-fold preprocessing) before any claim about model class is made. The defects listed in the table under Step 2 are real but were not the only ones.

### Step 1 — paradigm sweep

Same features, same CV folds, many model families. In `scikit-survival`:

```python
from sksurv.util import Surv
from sksurv.linear_model import CoxnetSurvivalAnalysis
from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis, \
                            ComponentwiseGradientBoostingSurvivalAnalysis
from sksurv.svm import FastSurvivalSVM
from sksurv.metrics import concordance_index_censored

y = Surv.from_arrays(d.event.astype(bool).values, d.time.values)
# impute -> scale -> 5-fold CV -> out-of-fold risk -> concordance_index_censored
```

**Result obtained here** (1,098 subjects, 369 events, 26 features):

| Model | Any | Moderate+ | Disabling |
|---|---|---|---|
| Penalized Cox | 0.613 | 0.658 | 0.634 |
| Random survival forest | 0.645 | 0.632 | 0.606 |
| Gradient-boosted survival | 0.634 | 0.603 | 0.604 |
| Componentwise GBS | 0.655 | 0.655 | 0.639 |
| Survival SVM | 0.643 | 0.667 | 0.615 |
| **5-variable clinical benchmark** | **0.613** | **0.655** | **0.648** |

Spread ≈ 0.05. On the disabling outcome the five-variable benchmark beat every sophisticated model.

### Step 2 — synthetic signal recovery

Generate outcomes from the **real covariate matrix** at known signal strength, and see where observed performance falls on the resulting curve.

```python
# fixed sparse signal support, reused at EVERY signal level
rng0 = np.random.default_rng(7)
support = rng0.choice(p, 6, replace=False)
beta0 = np.zeros(p); beta0[support] = rng0.normal(0, 1, 6)
lin0 = Xi @ beta0; lin0 = (lin0 - lin0.mean()) / lin0.std()

for snr in [0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70]:
    eta = lin0 * np.sqrt(snr / (1 - snr))
    T = (-np.log(rng.uniform(size=n)) / np.exp(eta)) ** (1/shape)
    T = T / np.median(T) * observed_median_followup
    # bisect the censoring scale until censoring matches the real cohort
    lo, hi = 0.01, 2000.0
    for _ in range(40):
        mid = (lo+hi)/2
        C = rng_c.exponential(mid, size=n)
        if (T > C).mean() > target_censoring: lo = mid
        else: hi = mid
```

**I got this wrong the first time. Four defects, all worth knowing:**

| Defect | Why it invalidates the result |
|---|---|
| Censoring not matched (37–45% synthetic vs 66% real) | C-index depends strongly on censoring; curves are not comparable |
| Signal support redrawn at each level | The curve confounds signal *strength* with signal *structure* |
| One replicate per level | Differences of 0.02–0.03 are uninterpretable |
| Placement read off one model's column | Different models implied different answers |

**Corrected result** (censoring bisected to 66%, fixed support, 3 replicates):

| True signal R² | Cox | RSF | GBS |
|---|---|---|---|
| 0.02 | 0.516 ± 0.028 | 0.495 ± 0.027 | 0.516 ± 0.019 |
| 0.05 | 0.550 ± 0.017 | 0.528 ± 0.021 | 0.532 ± 0.020 |
| 0.10 | 0.581 ± 0.018 | 0.561 ± 0.023 | 0.562 ± 0.016 |
| 0.20 | 0.630 ± 0.006 | 0.610 ± 0.009 | 0.604 ± 0.006 |
| 0.35 | 0.685 ± 0.005 | 0.666 ± 0.009 | 0.667 ± 0.009 |
| 0.50 | 0.738 ± 0.005 | 0.717 ± 0.006 | 0.717 ± 0.006 |
| 0.70 | 0.808 ± 0.005 | 0.787 ± 0.008 | 0.790 ± 0.006 |

Observed: Cox 0.612, RSF 0.642, GBS 0.628 → placement **R² ≈ 0.16 (Cox), 0.29 (RSF), 0.26 (GBS)**.

**Report the range, not a point.** The spread across models is itself informative. Note also that Cox beat the tree methods at every synthetic level but lost to RSF on real data — a hint that the real outcome has non-linear structure the linear generative model does not reproduce.

### Step 3 — what you still cannot conclude

Lin's decisive evidence was **outcome substitution**: replacing MoCA with the higher-fidelity SDMT raised AUROC from 0.596 to 0.725. That converts "the data is noisy" into "better measurement fixes it."

PPMI has no higher-fidelity dyskinesia instrument. The nearest equivalent — comparing severity thresholds — showed performance roughly flat. **Without a substitution demonstration, the measurement-ceiling argument is incomplete.** Know this before building a paper on it.

---

## 4.8 Control groups: is your effect disease-related or constitutional?

### The error this prevents

We found that women with PD had higher baseline striatal binding than men (caudate d = +0.34, p = 2×10⁻⁶) and wrote this up as "women have less denervation" — a striking line, because it inverts the expected direction.

It was wrong. PPMI enrols healthy controls; nobody checked them until late.

| Region | Healthy controls | Sporadic PD |
|---|---|---|
| Putamen | **d = +0.81** (p = 5×10⁻⁹) | d = +0.15 (p = 0.016) |
| Caudate | d = +0.48 (p = 0.0003) | d = +0.40 (p = 5×10⁻¹⁰) |
| Striatum | d = +0.78 (p = 1×10⁻⁸) | d = +0.31 (p = 1×10⁻⁶) |

Age-adjusted in controls: putamen β = +0.243, p = 2×10⁻⁹ (n = 239).

**The sex difference is larger in healthy brains than in diseased ones.** It is a constitutional difference in dopamine transporter availability — long documented in the imaging literature — that PD *attenuates*, most in the putamen, which PD affects first.

So the correct statements are:
- ✗ "Women with PD have less denervation"
- ✓ "Women have constitutionally higher striatal DAT binding; this difference is reduced by PD"
- ✓ "Baseline binding does not explain the sex difference in dyskinesia" — the elimination itself stands, since adjusting for SBR leaves the sex hazard ratio unmoved

### The general rule

**Any between-group difference in a disease cohort needs a disease-free comparison before it can be called disease-related.** Ask of every such finding: would this difference exist in people without the disease?

This applies to imaging, biomarkers, cognition, anthropometrics — anything with a normative sex, age or ancestry difference.

```python
# the check, in full
for name, cohort in [('HC', healthy_controls), ('PD', patients)]:
    j = cohort.join(baseline_measure)
    f = j.loc[j.female == 1, var].dropna()
    m = j.loc[j.female == 0, var].dropna()
    d = (f.mean() - m.mean()) / np.sqrt((f.var() + m.var()) / 2)
    print(name, var, round(d, 2), stats.ttest_ind(f, m, equal_var=False)[1])
```

Three minutes. It would have kept a wrong sentence out of a manuscript draft.

### What a control group cannot do

Healthy controls have no exposure and no outcome, so they cannot be analysed for the outcome itself. "Study the healthy women to find what protects them" is not available: they are not protected from dyskinesia, they are ineligible for it. Controls answer *interpretation* questions, not *outcome* questions.

---

## 4.9 Two measurement errors worth knowing

### Median-of-lines is not a dose

Medication logs record one row per prescription. A patient on levodopa, an agonist and a MAO-B inhibitor has three concurrent rows. The **median of those rows is not a daily dose** — it is the middle prescription.

We used median-of-lines as the dose measure in several analyses. It understated daily exposure roughly two-fold: median 225 mg by that measure, 450 mg when computed correctly.

```python
# WRONG
dose = led[led.LEDDn.notna()].groupby('PATNO').LEDDn.median()

# RIGHT — sum concurrently active entries, sampled over follow-up
def daily_leddd(pt, t0, tmax, entries):
    vals = []
    for m in np.arange(0, max(tmax, 0.25), 0.25):
        mid = t0 + pd.Timedelta(days=m*365.25)
        s = sum(v for a, b, v in entries
                if pd.notna(a) and a <= mid and (pd.isna(b) or b >= mid))
        vals.append(s)
    vals = [v for v in vals if v > 0]
    return (np.mean(vals), np.max(vals)) if vals else (np.nan, np.nan)
```

The consequence was not cosmetic: a "resistant phenotype" defined as ≥300 mg/day contained 17 women under the wrong measure and 44 under the right one.

### Exposure sequences contaminated by the outcome

Reconstructing treatment paths, we initially included drugs started within a year *after* levodopa. That puts `LD→AMA` in the feature set — and amantadine after levodopa is prescribed *because of* dyskinesia. The exposure then encodes the outcome.

Restricting to strictly pre-levodopa initiation fixes it. Two related rules:
- **Simultaneous is not prior.** A drug started the same month as levodopa is not "before levodopa."
- **Adjust for the clock.** Patients with longer pre-levodopa sequences took longer to reach levodopa (2.38 vs 0.15 years, p = 10⁻⁴⁴). Without that covariate, treatment path is a proxy for disease duration and shows spurious effects.

---

# PART 5A — AUDITING YOUR OWN FINDINGS

This is the part of the guide that matters most, and the part no methods paper teaches.

## 5A.1 The asymmetry of scrutiny

The strongest predictor of whether a finding survives is how hard you tried to break it, and the natural tendency is to try hardest on results you dislike. Every error in this project followed the same pattern: an attractive result, sensitivity analyses that could only confirm it, and a defect found later by someone asking "check that properly."

**Rule: the more you like a result, the more adversarial the check should be.**

## 5A.2 A checklist for any new finding

1. **Print the raw data behind the derived quantity.** Before interpreting a transition, an event, or a slope, look at the actual scores producing it.
2. **Ask what the finding would look like if it were an artefact**, then test for exactly that. For a threshold-crossing artefact: are events clustered at the minimum score? Do they revert? Do the same people oscillate?
3. **Check durability.** Does the event persist, or recur in the same person?
4. **Test the same question a different way.** If a transition model and a survival model disagree, the disagreement is the finding.
5. **Inspect your own sensitivity analyses.** Verify that the "stricter" definition is actually stricter in the way you think.
6. **State the number of events supporting each claim.** 16 durable remissions cannot support a covariate model, however elegant the method.
7. **Check a disease-free comparison group** before calling any between-group difference disease-related (§4.8).
8. **Verify that a derived measure means what its name says** — a "dose" that is a median of prescription lines is not a dose (§4.9).
9. **Check whether the comparison is confounded by design** — different assays, different eras, different instruments.

## 5A.3 Simulation-specific checks

When you simulate, the simulation must match the real data on everything that affects the metric:

- **Censoring rate** — solve for it rather than guessing
- **Follow-up distribution** — median and shape
- **Event count** — a synthetic dataset with twice the events is not comparable
- **Signal structure held fixed** across conditions, varying only strength
- **Multiple replicates** with reported variance
- **Report model-dependence** of any placement

## 5A.4 Literature search before, not after

This project ran a full analysis and then discovered, in sequence, that:

- the sex association was established (Hassin-Baer 2011; Zappia 2005; Tran 2018; Endrizzi 2026)
- the field's own explanation (dose per kg) was flagged as unproven, which *was* the opening
- but weight-normalized dose is not exposure (Kumagai 2014; Martinelli 2003), so that elimination was weaker than claimed
- denervation independence had been reported, underpowered (PMID 19855268)
- the multi-state method was published for another disease (Liang 2026)
- the measurement-ceiling design was published for PD cognition (Lin & Grewal 2026)
- ML prediction of motor complications was published three weeks earlier (Endrizzi 2026)

**Every one of these would have been found by two days of searching before the analysis began.** The order matters: search first, then analyse the gap that remains.

### How to search properly

- Go **backwards from key papers** (their reference lists) and **forwards** (who cites them) — more productive than keyword search
- Search the **instrument**, not just the concept (`"MDS-UPDRS Part IV" longitudinal`)
- Search **outside your disease** for methods (`multistate model remission relapse cohort`)
- Use **Europe PMC** for full-text search — a method may appear only in someone's Methods section
- **Stopping rule:** three consecutive searches returning only papers you have already seen

## 5A.5 Knowing when to stop

Signals that further analysis is not improving the work:

- Each new analysis narrows the claim rather than extending it
- You are adding modalities or methods because they exist, not because a question requires them
- You have asked "is this good enough" more than twice
- The analysis has been complete for days and the writing has not started

---

# PART 5B — PACKAGING THE PROJECT FOR GITHUB

PPMI's Data Use Agreement **prohibits redistribution of participant-level data**. Nothing from `data/` goes in the repository. What you publish is the code and the documentation that lets someone with their own access reproduce you exactly.

```
lid-sex-differences/
├── README.md              # what this is, how to obtain the data, exact file names + pull dates
├── LICENSE                # MIT or Apache-2.0 for code
├── environment.yml        # conda environment, pinned
├── config.yaml            # paths, thresholds, random seeds
├── .gitignore             # data/ first line
├── data/
│   ├── raw/               # gitignored, never edited
│   └── processed/         # gitignored, regenerable
├── src/
│   ├── 01_build_cohort.py
│   ├── 02_outcomes.py
│   ├── 03_survival.py
│   ├── 04_multistate.py
│   ├── 05_ml_sweep.py
│   └── 06_synthetic.py
├── results/
│   ├── figures/
│   └── tables/            # small enough to commit
└── docs/
    ├── analysis_plan_frozen.md
    ├── amendment_log.md
    ├── statistics_guide.md
    └── replication_guide.md
```

**The README must contain:** the LONI download instructions, the exact file names with date stamps, the derived cohort counts (so someone can verify their build matches), the environment setup, and the run order.

**Commit the amendment log.** A repository showing what was planned, what was added afterward, and what failed an audit is more credible than one presenting only clean results. The multi-state audit in §4.6 is the most useful thing in this project for anyone else — include it.

**Add checksums** of your raw files so you can prove the data did not change under you.

---

# PART 5 — WHAT THE LITERATURE ALREADY SAYS

Read these before writing. They determine what you can claim.

| Paper | Finding | Implication |
|---|---|---|
| **Hassin-Baer 2011**, *J Neurol* 258:2048 | Female HR 1.83 (1.15–2.90); median time to LID 4y vs 6y | The sex effect is **established**. You replicate it. |
| **Zappia 2005**, *Arch Neurol* 62:601 | Sex differences in clinical/genetic determinants of peak-dose LID | Foundational citation for the sex association |
| **Kumagai 2014** | Higher levodopa AUC in women, including weight-adjusted, p<0.0001 | mg/kg ≠ equal exposure. **Limits your candidate A claim.** |
| **Martinelli 2003**, *Neurol Sci* 24:192 | Higher AUCw in women, **independent of body weight**; reduced clearance; but **no AUC difference between dyskinetic and non-dyskinetic patients** | Exposure doesn't track dyskinesia — partially rescues candidate A elimination |
| **2009 SPECT study**, PMID 19855268 | LID independent of denervation extent; n=24, explicit power caveat | Convergent with candidate B; you are the powered version |
| **Sharma 2010**, *Park Relat Disord* 16:490 | Female gender "not independent of other factors and probably has to do with lower body weight"; **"This has not been proven though"** | **The sentence that justifies your paper** |
| **Tran 2018**, *J Neural Transm* 125:1109 | Review: "gender effects related to dyskinesia have not been determined yet" | States the gap explicitly |
| **Hong 2014**, *Neurology* 82:1597 | Presynaptic dopamine depletion predicts LID | The claim your benchmark analysis speaks to |
| **Endrizzi 2026**, *npj Park Dis* (in press) | Explainable ML, 247 patients, 3-year LID prediction MCC 0.28. States female sex and younger onset "consistently reported across studies as risk factors for **both** motor fluctuations and LID" | Confirms the sex association is established, **and** that it applies to both complications — corroborating the equivocal wearing-off result in §4.5 |
| **Liang 2026**, *iScience* 29:116438 | Continuous-time multi-state Markov model of post-stroke depression; separate predictors of deterioration and recovery; flags competing-event bias on sojourn time | **Methodological precedent for §4.6.** Cite it; adopt its mortality caveat |
| **Hauser 2019**, *J Park Dis* 9:591 | Diary data at 30-min intervals; within-day transitions between OFF / Good ON / ON-with-dyskinesia | The existing "state transition" literature in LID — **within-day, not long-term.** Cite to distinguish |
| **Picconi 2003**, *Nat Neurosci* 6:501 / **Centonze 2007**, *Nat Clin Pract Neurol* 3:572 | LTP induced normally in LID models but depotentiation absent | Mechanism for the sojourn-time finding |
| **Jenner 2000**, *J Neurol* 247(S2):II/43 | Priming: once induced, dyskinesia persists for months of drug withdrawal | Behavioural-level mechanism for the same |
| **Yoo 2019**, *Neurology* 92 | LID converters show faster frontal executive decline, HR 3.94 for dementia conversion | LID as marker of broader disease trajectory |

**What this means for your framing.** You are not discovering the sex difference. You are providing the first adequately powered test of the explanations the field has proposed for it — and showing that denervation fails, that co-medication, vascular risk, severity, onset age and striatal gene expression fail, and that dose normalization does not remove it, while acknowledging that plasma exposure remains unmeasured.

---

# PART 6 — REPRODUCIBILITY PRACTICE

**Freeze your analysis plan before you look at outcome-related data.** Write the primary model, the candidates, the decision rules and the gates. Timestamp it. Store it somewhere with independent provenance.

**Maintain an amendment log.** Every post-freeze analysis gets a dated entry with its rationale and result, including the ones that found nothing, and including the ones later retracted after audit.

**Tier your results:**
- *Replication* — what was already known
- *Pre-specified* — tests named in the frozen plan
- *Exploratory* — everything added afterward
- *Retracted* — analyses withdrawn after auditing, with the reason

That last tier is unusual and worth keeping. It is the difference between a project you can defend and one you can only present.

**Record download dates and file versions.** Raw PPMI tables change daily.

**Check every variable's value distribution before analysis.** A `value_counts()` takes seconds and catches sentinel codes (101), impossible values (height 0 cm), and encoding surprises.

**Rerun the whole pipeline from raw files independently before trusting any downstream result.** Confirm cohort and event counts match before interpreting anything.

---

# PART 7 — GLOSSARY

| Term | Definition |
|---|---|
| **AADC** | Aromatic L-amino acid decarboxylase; converts levodopa to dopamine |
| **AUC** | Area under the curve — drug exposure, or model discrimination |
| **Basal ganglia** | Subcortical motor control circuits |
| **Bradykinesia** | Slowness of movement |
| **Censoring** | Follow-up ended before the event; partial information |
| **Chorea** | Irregular flowing involuntary movements |
| **COMT** | Catechol-O-methyltransferase; degrades levodopa |
| **DARPP-32** | D1 signalling hub (gene `PPP1R1B`) |
| **DAT** | Dopamine transporter; DaTscan target |
| **Dystonia** | Sustained abnormal posture |
| **Hazard ratio** | Ratio of instantaneous event rates between groups |
| **LEDD** | Levodopa equivalent daily dose |
| **LID** | Levodopa-induced dyskinesia |
| **LOCF** | Last observation carried forward |
| **MSN** | Medium spiny neuron — striatal projection neuron |
| **Nigrostriatal pathway** | SNpc → striatum dopaminergic projection |
| **NSD-ISS** | Neuronal Synuclein Disease Integrated Staging System |
| **Pulsatile stimulation** | Fluctuating dopamine levels from short-half-life oral dosing |
| **SAA** | Seed amplification assay for misfolded alpha-synuclein |
| **SBR** | Specific binding ratio — DaTscan quantification |
| **SNpc** | Substantia nigra pars compacta |
| **Striatum** | Caudate + putamen (+ nucleus accumbens) |
| **Synucleinopathy** | Disease with alpha-synuclein aggregation |
| **ΔFosB** | Stable transcription factor accumulating in dyskinetic MSNs |
