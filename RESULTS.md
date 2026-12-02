# Results

**Status: provisional.** Every number below comes from PPMI tables pulled between
28 August and 16 November 2026, without the in-clinic RBD questionnaire. Final numbers need
a single-date pull and the remaining items in [Open items](#14-open-items). Intervals are
95% bootstrap intervals over patients. For most comparisons they hold fitted predictions
fixed, so they are somewhat too narrow (see §3).

Each section names the script that produced it. Tables are in [`results/tables/`](results/tables).

---

## 1. Cohort

`analysis/pipeline.py`

| Step | Patients |
|---|---|
| PPMI participants with Parkinson's disease | 2,230 |
| Ever enrolled (screen failures, declined, excluded removed) | 1,713 |
| Sporadic (genetic sub-cohorts removed) | 1,359 |
| Ever started levodopa | 1,132 |
| ≥ 1 Part IV assessment after levodopa start, follow-up > 0 | 1,099 (369 dyskinesia events) |
| … with a complete clinical benchmark | 906 (342 events) |

Time origin: first levodopa prescription. Every predictor is measured on or before that date.

**Clinical benchmark (6 variables):** sex, age at levodopa start, OFF MDS-UPDRS Part III,
weight, initial levodopa-equivalent dose per kg (first 3 months), time from first
antiparkinsonian drug to levodopa.

**Outcomes:** any dyskinesia (Part IV item 4.1 or 4.2 > 0); moderate or worse (4.1 ≥ 2);
wearing-off (4.3, 4.4 or 4.5 > 0); and, from §6, sustained dyskinesia (positive at two
consecutive visits) and examiner-observed dyskinesia (Part III `DYSKPRES`).

## 2. The simple clinical model

`analysis/enrichment.py` · `enrichment_calibration.csv`

Ridge Cox with the penalty chosen by nested cross-validation; out-of-fold predictions.

| Endpoint | Patients | Events | C-index | Calibration slope (1 = ideal) |
|---|---|---|---|---|
| Any dyskinesia | 906 | 342 | 0.656 | 1.07 (0.81, 1.33) |
| Sustained dyskinesia | 902 | 212 | 0.685 | 1.19 (0.90, 1.49) |

Predicted vs observed 3-year risk (Kaplan–Meier) by fifths of predicted risk, any dyskinesia:

| Fifth | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Predicted | 0.19 | 0.24 | 0.28 | 0.32 | 0.44 |
| Observed | 0.15 | 0.22 | 0.27 | 0.32 | 0.49 |

## 3. Biological modalities add no meaningful gain

`analysis/pipeline.py` · `incremental_value_results_v2.csv`, `incremental_value_results_v2_incident_users.csv`

Benchmark vs benchmark + one modality, on identical patients and folds. Δ = change in
out-of-fold C-index. Equivalence margin 0.05, set after the first run from §5.

| Outcome | Modality | n | Events | Benchmark | + Modality | Δ (95% CI) | q |
|---|---|---|---|---|---|---|---|
| Dyskinesia, any | DaTscan | 749 | 283 | 0.666 | 0.667 | +0.001 (−0.008, +0.009) | 0.86 |
| | SAA (24-h assay) | 514 | 135 | 0.714 | 0.694 | −0.021 (−0.040, −0.004) | 0.06 |
| | Nigral DTI | 138 | 93 | 0.611 | 0.591 | −0.020 (−0.041, 0.000) | 0.16 |
| | Non-motor* | 900 | 339 | 0.655 | 0.658 | +0.003 (−0.002, +0.008) | 0.51 |
| Dyskinesia, moderate+ | DaTscan | 750 | 120 | 0.671 | 0.661 | −0.010 (−0.020, 0.000) | 0.16 |
| | SAA | 515 | 47 | 0.721 | 0.690 | −0.031 (−0.053, −0.009) | 0.05 |
| | Nigral DTI | 138 | 44 | 0.600 | 0.583 | −0.017 (−0.041, +0.005) | 0.30 |
| | Non-motor* | 902 | 143 | 0.688 | 0.689 | +0.001 (−0.006, +0.008) | 0.81 |
| Wearing-off | DaTscan | 736 | 477 | 0.584 | 0.589 | +0.006 (−0.006, +0.017) | 0.58 |
| | SAA | 507 | 296 | 0.592 | 0.595 | +0.004 (−0.015, +0.024) | 0.81 |
| | Nigral DTI | 136 | 116 | 0.579 | 0.568 | −0.011 (−0.027, +0.006) | 0.38 |
| | Non-motor* | 884 | 581 | 0.579 | 0.578 | −0.001 (−0.005, +0.003) | 0.81 |

\*MoCA + SCOPA-AUT (in-clinic RBDSQ not available).

- The largest gain is +0.006. Every upper bound is below +0.024, so a gain of 0.05 or more is excluded in all 12.
- The negative deltas are the cost of adding weak features to a small model, not evidence of harm.
- Restricting to patients first assessed within a year of starting levodopa gives the same picture: no gain above +0.004.
- **Intervals are too narrow.** Refitting the models inside each bootstrap resample widened one interval about three-fold (DTI, any dyskinesia: −0.091 to +0.034).

## 4. Machine-learning models add nothing either

`analysis/multi_model.py` · `multi_model_results.csv`

The same 12 comparisons under four model classes, with identical folds and grids fixed in advance.

| Model | Mean Δ | Largest Δ | Gain ≥ 0.05 excluded | Clinical-only model vs ridge Cox (mean) |
|---|---|---|---|---|
| Ridge Cox | −0.007 | +0.006 | 12 of 12 | reference |
| Random survival forest | −0.007 | +0.015 | 12 of 12 | −0.027 (worse in 11 of 12) |
| Gradient-boosted Cox | −0.008 | +0.013 | 12 of 12 | −0.022 (worse in 10 of 12) |
| Cox-loss MLP | −0.007 | +0.046 | 11 of 12 | −0.011 (worse in 10 of 12) |

- No model class beats ridge Cox significantly on the clinical variables, with or without a modality.
- The one positive FDR-significant gain (gradient boosting, non-motor, moderate+ dyskinesia: +0.008) is below the margin and not reproduced by the other models.
- The MLP's +0.046 (DTI, moderate+ dyskinesia, 44 events) has an interval of −0.020 to +0.107. The MLP is a small custom implementation and failed the non-linear recovery test (§5).

## 5. The design could have detected a real gain

`analysis/synthetic_recovery.py` · `synthetic_recovery_results.csv`

Real covariates of the DaTscan comparison (749 patients, 62% censoring); a signal of known
size planted in the DaTscan block; 5 replicates per cell; same models and grids.

| Planted signal | True gain | Ridge Cox | Forest | Boosting | MLP |
|---|---|---|---|---|---|
| None | 0 | −0.004 (0/5) | −0.005 (0/5) | +0.001 (0/5) | −0.002 (0/5) |
| Linear, weak | 0.011 | +0.011 (2/5) | −0.002 (0/5) | +0.004 (0/5) | +0.015 (2/5) |
| Linear, medium | 0.051 | +0.050 (5/5) | +0.046 (4/5) | +0.047 (4/5) | +0.055 (5/5) |
| Linear, strong | 0.115 | +0.117 (5/5) | +0.114 (5/5) | +0.119 (5/5) | +0.123 (5/5) |
| Non-linear, weak | 0.011 | −0.004 (0/5) | +0.001 (0/5) | +0.005 (1/5) | −0.001 (0/5) |
| Non-linear, medium | 0.048 | 0.000 (0/5) | +0.022 (2/5) | +0.021 (3/5) | −0.002 (0/5) |
| Non-linear, strong | 0.075 | −0.006 (0/5) | +0.054 (5/5) | +0.050 (5/5) | +0.006 (2/5) |

Mean recovered Δ (replicates in which the gain was detected). No false positives in 20 null runs.
A gain of about 0.05 is detected reliably; about 0.01 is not.

## 6. Outcome definition and the meaning of dyskinesia onset

`analysis/outcome_definitions.py`, `outcome_definitions_sensitivity.py`, `onset_endpoint.py`

Same 822 patients and clinical model, five outcome definitions fixed in advance:

| Definition | Events | C-index | Δ vs any (95% CI) |
|---|---|---|---|
| Any dyskinesia | 337 | 0.647 | — |
| Moderate+ | 141 | 0.681 | +0.034 (−0.013, +0.079) |
| Sustained | 212 | 0.684 | +0.037 (+0.008, +0.067) |
| Examiner-observed | 280 | 0.628 | −0.019 (−0.055, +0.014) |
| Patient-reported and examiner-observed | 250 | 0.648 | +0.001 (−0.027, +0.028) |

- The sustained gain is fragile: +0.017 (−0.009, +0.043) if an unconfirmable last-visit positive counts as an event, +0.010 (−0.022, +0.040) if those 58 patients are excluded.
- No modality adds value under any definition (largest Δ +0.002).
- *Exploratory:* first reports confirmed at the next visit are predicted at C = 0.691; first reports that revert, at 0.574.

**First-ever positive reports** (371): 169 confirmed at the next visit, 127 reverted, 75 had no later visit.

| At the first positive visit | Confirmed | Transient | p |
|---|---|---|---|
| Item 4.1 ≥ 2 | 18.9% | 10.2% | 0.049 |
| Examiner saw dyskinesia | 51.8% | 40.2% | 0.057 |
| Levodopa cut ≥ 10% in the next 6 months | 6.7% | 13.3% | 0.067 |
| Years since levodopa (median) | 2.50 | 2.25 | 0.89 |

- None of 15 comparisons survives correction for multiple testing.
- 67% of transient reporters with further visits were positive again (median 1.1 years later); 47% went on to sustained dyskinesia.
- The reversion rate differs by era: 39% (enrolled 2010–2015) vs 56% (2016+), p = 0.017.

Hazard ratios per SD under different endpoints (n = 814) show the same direction with
overlapping intervals; no ratio of sustained to any excludes 1 (`endpoint_hazard_ratios.csv`).

## 7. Treatment course after baseline does not help

`analysis/landmark.py` · `landmark_results.csv`

Patients still dyskinesia-free at a landmark; exposure strictly before the landmark.

| Landmark | Patients | Events | Baseline only | + dose history (Δ) | + clinical course (Δ) |
|---|---|---|---|---|---|
| 1 year | 685 | 266 | 0.608 | +0.010 (−0.004, +0.024) | +0.016 (−0.006, +0.037) |
| 2 years | 482 | 203 | 0.572 | +0.018 (−0.007, +0.041) | +0.024 (−0.011, +0.055) |
| 3 years | 295 | 150 | 0.558 | −0.013 (−0.035, +0.004) | −0.012 (−0.044, +0.017) |

Lagging exposure by 6 months: −0.003 to −0.018. Dose varies little in this early cohort
(middle half 300–450 mg levodopa at 1 year).

## 8. The null is not specific to dyskinesia

`analysis/positive_control.py` · `positive_control_results.csv`

| Outcome | Modality | n | Events | Benchmark | Δ (95% CI) |
|---|---|---|---|---|---|
| Hoehn & Yahr ≥ 3 | DaTscan | 734 | 129 | 0.696 | +0.002 (−0.024, +0.028) |
| | SAA | 504 | 67 | 0.668 | +0.009 (−0.037, +0.057) |
| | Nigral DTI | 130 | 57 | 0.698 | +0.006 (−0.020, +0.032) |
| | Non-motor | 867 | 185 | 0.659 | +0.012 (−0.018, +0.043) |
| MoCA ≤ 21 | DaTscan | 703 | 75 | 0.659 | +0.020 (−0.039, +0.080) |
| | SAA | 488 | 52 | 0.651 | −0.034 (−0.071, −0.004) |
| | Non-motor | 836 | 107 | 0.674 | **+0.102 (+0.054, +0.152)** |

The pipeline detects a real gain (non-motor → cognition; partly tautological, as the block
contains baseline MoCA). DaTscan, SAA and DTI add nothing for either milestone.

## 9. Why the modalities fail: weak and partly redundant

`analysis/modality_alone.py` · `redundancy_results.csv`, `redundancy_feature_overlap.csv`

| Outcome | DaTscan alone | SAA alone | Non-motor alone | Nigral DTI alone |
|---|---|---|---|---|
| Dyskinesia, any | 0.569 (0.525, 0.610) | 0.575 (0.521, 0.628) | 0.552 (0.517, 0.585) | 0.483 (0.419, 0.541) |
| Dyskinesia, moderate+ | 0.502 | 0.491 | 0.537 | 0.467 |
| Wearing-off | 0.541 | 0.553 | 0.513 | 0.469 |

A weak signal exists for any dyskinesia, none for moderate+, none from DTI. Part of it is
a proxy for clinical variables: caudate binding tracks age (ρ = −0.37), putamen binding
tracks time to levodopa (−0.22), MoCA tracks age (−0.27). The clinical variables explain
only 4–19% of any modality feature.

## 10. Measurement: what MDS-UPDRS Part IV misses

### 10.1 Pessimistic noise ceiling

`analysis/noise_ceiling.py` · `noise_ceiling_results.csv`

Treating every reversion as error, a perfect predictor would reach about C = 0.75 on the
any-dyskinesia outcome. This model predicted that the sustained outcome would gain about
0.12; the real gain was at most 0.04, so most reversions are **not** pure error.

### 10.2 Latent-state models

`analysis/hmm_two_state.py`, `hmm_three_state.py`, `hmm_three_state_bootstrap_ceiling.py`

Continuous-time hidden Markov models on 1,101 patients and 5,971 visits, with two fallible
indicators per visit: the patient report (Part IV) and the examiner item (Part III).

**Two-state model** (`hmm_estimates.csv`): the patient report detects dyskinesia at 84.7%
(80.9, 87.5) of visits and is falsely positive at 2.2% (1.5, 2.9); the examiner detects
60.2% (56.0, 64.0) and is falsely positive at 1.3% (0.9, 1.8). Both true remission and false
reports are needed (likelihood ratios 340 and 115).

**Three-state model** (none → early → established; `three_state_estimates.csv`), preferred
by BIC (8,756 vs 8,988), stable over 40 random starts:

| Quantity | Estimate (95% CI) |
|---|---|
| Patient report positive: none / early / established | 1.2% (0.7, 2.0) / 66.5% (56.7, 73.3) / 98.5% (96.0, 100) |
| … reported as moderate+ (4.1 ≥ 2): early / established | 6.6% (3.6, 8.7) / 48.0% (38.7, 58.7) |
| Examiner positive: none / early / established | 0.5% (0.2, 1.0) / 41.9% (33.7, 48.3) / 82.1% (77.3, 87.6) |
| Onset rate per year, 0–2 / 2–5 / 5+ years on levodopa | 0.12 (0.10, 0.15) / 0.20 (0.16, 0.26) / 0.33 (0.25, 0.42) |
| Early → none (remission), per year | 0.21 (0.14, 0.32) |
| Early → established, per year | 0.20 (0.14, 0.34) |
| Established → early, per year | 0.14 (0.07, 0.24) |
| Levodopa dose cut, rate ratio on improvement | 1.60 (0.89, 2.62); likelihood-ratio p = 0.13 |

Estimates are from the model that includes the dose-cut covariate (100 bootstrap
resamples); without it, values agree to within 0.02. Under this model, a first report that
reverts is most often early dyskinesia missed at the next visit (about 48%), then a report
without dyskinesia (about 28%), then a true remission (about 23%). Because of the misfit
below, treat that split as approximate.

Fit: 10 of 11 summary statistics reproduced. The model under-predicts examiner agreement at
first reports that later revert (30.5% predicted, 22.6–37.8; 40.2% observed).

**Measured prediction ceiling** (`three_state_ceiling.csv`): a perfect predictor reaches
C ≈ 0.84 on the any-dyskinesia outcome. Measurement costs about 0.05: the benchmark's 0.65
corresponds to a true C near 0.69. The model's predicted sustained-outcome C at that level
(0.675) matches the observed 0.684.

### 10.3 Validation

| Check | Result |
|---|---|
| Same model in R `msm` 1.7.1 (`msm_validation_*.R`) | −log-likelihood 4505.53 vs 4505.52 (two-state), 4353.90 vs 4353.71 (three-state); estimates agree to 3 decimals |
| Hui–Walter latent class model, no transition structure (`hui_walter.py`) | Report detects 0.863 (0.829, 0.900), false 0.023; examiner detects 0.623 (0.579, 0.669), false 0.011. Fit p = 0.09 |

Robust across methods: false reports are rare (1–3% of visits); at the two-state level the
report detects about 85% and the examiner about 60%. **Model-dependent:** the existence of a
hard-to-detect early state. Two measures at a single visit cannot distinguish it; the
three-state model identifies it only through its time structure.

## 11. Sex differences (exploratory)

`analysis/hmm_by_sex.py`, `hmm_onset_covariates*.py`

- **The difference lies in the disease course, not the instrument.** After allowing transitions to differ by sex, measurement does not differ (p = 0.61).
- **Women's excess is early.** Onset rate ratio, women vs men, adjusted for dose per kg, weight, age, OFF motor score and time to levodopa:

| Period | Rate ratio (95% CI) |
|---|---|
| First 2 years on levodopa | 1.85 (1.42, 2.41) |
| After 2 years | 0.88 (0.66, 1.19) |
| Averaged | 1.23 (1.00, 1.50) |

Using current levodopa per kg instead of initial dose gives 1.84 (1.42, 2.39) for the first
2 years. The 2-year split was chosen after seeing the by-sex model and needs replication.
Intervals hold the other 15 model parameters fixed, so they are slightly too narrow.

## 12. Pattern mining

`analysis/patterns_*.py`, `aoi.py`, `buc.py`, `buc_permutation.py`

930 patients split at random into discovery and validation halves; 56 pre-levodopa items.

**Association rules** that replicated, with odds ratios adjusted for the six clinical variables (post hoc):

| Rule | Outcome | Validation risk (with vs without) | Adjusted OR |
|---|---|---|---|
| Levodopa as first drug and young | Dyskinesia by 3 y | 0.69 vs 0.35 | 3.02 (1.54, 5.94) |
| Levodopa as first drug and young | Wearing-off by 3 y | 0.90 vs 0.76 | 3.12 (1.37, 7.12) |
| Low weight | Dyskinesia by 3 y | 0.53 vs 0.34 | 2.35 (1.29, 4.28) |
| Female | Dyskinesia by 3 y | 0.52 vs 0.33 | 1.67 (1.06, 2.64) |
| Low dose per kg and low MoCA | Dyskinesia by 3 y | 0.17 vs 0.42 | 0.34 (0.14, 0.81) |
| MoCA < 26 and low initial dose | Dyskinesia by 3 y | 0.20 vs 0.41 | 0.28 (0.12, 0.65) |
| Fast SAA seeding and male | Wearing-off by 3 y | 0.72 vs 0.86 | 0.31 (0.17, 0.58) |

- The cognition rule holds partly with examiner-observed dyskinesia (OR 0.32; 0.11, 0.94 for one version), so it is not wholly under-reporting.
- The SAA rule is weak on the full time-to-event outcome (HR 1.10 per SD, p = 0.14) and sits on an assay batch effect.
- High dose per kg was the strongest rule in discovery and failed in validation, showing how small the halves are.

**Ordered event sequences** (both halves):

| Order | A first | B first | Same month |
|---|---|---|---|
| Wearing-off → dyskinesia | 56% | 17% | 27% |
| Levodopa ≥ 1.5× initial → dyskinesia | 70% | 26% | 3% |
| Patient-reported → examiner-observed dyskinesia | 35% | 15% | 50% |
| Wearing-off → COMT inhibitor added | 76% | 19% | 5% |

**Attribute-oriented induction:** generalisation kept only clinical attributes (dose per
kg, age, weight, motor score). One description replicated (older, lower dose → less
wearing-off by 3 years: 71% vs 82%, p = 0.03).

**BUC iceberg cube** (11 dimensions, 7.2 million possible cells): one replicated cell,
age < 55 → dyskinesia by 3 years (validation 59%, p = 0.007). Permutation test of subgroup
structure (post hoc):

| Outcome | Dimensions | Deviating cells observed | Expected | p |
|---|---|---|---|---|
| Dyskinesia by 3 y | Clinical and treatment | 13 | 0.9 | 0.005 |
| | Biological and non-motor | 2 | 0.2 | 0.08 |
| Wearing-off by 3 y | Clinical and treatment | 13 | 1.6 | 0.02 |
| | Biological and non-motor | 0 | 0.3 | 1.00 |

## 13. The simple model is useful for trial design

`analysis/enrichment.py` · `enrichment_trial_sizes.csv`

Two-arm prevention trial, 1:1, 3-year follow-up, 80% power, target hazard ratio 0.60
(120 events). Death and dropout not included.

| Recruit | Eligible | 3-year risk | Trial size (95% CI) | vs all-comers | Screened |
|---|---|---|---|---|---|
| **Any dyskinesia** | | | | | |
| Everyone | 100% | 0.29 | 503 (445, 577) | 100% | 503 |
| Top 1/2 of predicted risk | 50% | 0.39 | 374 (322, 437) | 74% | 748 |
| Top 1/3 | 33% | 0.44 | 328 (285, 399) | 65% | 983 |
| Age < 55 | 14% | 0.49 | 295 (239, 384) | 59% | 2,085 |
| **Sustained dyskinesia** | | | | | |
| Everyone | 100% | 0.16 | 926 (776, 1134) | 100% | 926 |
| Top 1/3 | 33% | 0.26 | 562 (457, 756) | 61% | 1,685 |
| Age < 55 | 14% | 0.32 | 463 (344, 702) | 50% | 3,291 |

Recruiting the top third of predicted risk cuts trial size by 35–39% using only routine
clinical data at levodopa start, at the cost of about twice as much screening.

## 14. Open items

1. Single-date PPMI pull, including the in-clinic RBD questionnaire.
2. Refit bootstrap for all final intervals.
3. Decide whether to penalise only the modality coefficients (removes artificial negative deltas).
4. Replace the custom MLP with an established implementation or drop it.
5. Points score and parsimony check for the simple model.
6. Internal-external validation by site or enrolment era; TRIPOD+AI reporting.
7. Literature check for prior latent-state models of MDS-UPDRS Part IV.
8. Replication in a second cohort.

## Summary

Six routine clinical variables predict levodopa-induced dyskinesia (C ≈ 0.66, well
calibrated) as well as DaTscan, α-synuclein SAA, nigral DTI and non-motor scores combined
with any of four model classes. The design could detect a gain of 0.05. Part IV misses part
of early dyskinesia, which costs about 0.05 of C-index; the rest of the shortfall is
information that baseline data do not carry. The simple model is still useful: it can cut
a prevention trial by about a third.
