# Analysis scripts

Run them through `../run_all.py`, which executes them in order with `output/` as the working
directory. Each script opens with a docstring stating its plan; where a choice was made
after seeing results, the docstring says so.

Scripts import each other by name, so keep them in one folder.

## Core

| Script | What it does | Writes |
|---|---|---|
| `pipeline.py` | Loads PPMI, builds the cohort, time origin, outcomes, clinical benchmark and modality blocks (PART 1, the only cohort-specific code), and runs the incremental-value audit (PART 2) | `incremental_value_results.csv`, `incremental_value_results_incident.csv` |
| `outcome_definitions.py` | Builds five dyskinesia definitions on a common patient set and compares how well the clinical model predicts each | `outcome_arm_benchmark.csv`, `outcome_arm_incremental.csv` |
| `outcome_definitions_sensitivity.py` | Alternative handling of unconfirmable positives; confirmed vs transient onsets | (printed) |

To use another cohort, rewrite `load_ppmi()` in `pipeline.py` so it returns the same columns,
and leave PART 2 unchanged.

## Model classes and power

| Script | What it does |
|---|---|
| `multi_model.py` | Benchmark vs benchmark + modality within ridge Cox, random survival forest, gradient-boosted Cox and a Cox-loss MLP (grids fixed in advance). Run in two parts |
| `multi_model_summary.py` | Combines the parts, FDR within model class |
| `synthetic_recovery.py` | Plants linear and non-linear signal of known size in the real covariates and checks recovery. Run in two parts |
| `synthetic_recovery_summary.py` | Combines the parts |

## Why the ceiling

| Script | What it does |
|---|---|
| `landmark.py` | Adds dose history and clinical course up to 1, 2 and 3 years after levodopa start |
| `positive_control.py` | Same audit for Hoehn & Yahr ≥ 3 and MoCA ≤ 21 |
| `noise_ceiling.py` | Prediction ceiling under a pessimistic pure-error model of reversions |
| `modality_alone.py` | Each modality alone: uninformative or redundant? |
| `onset_endpoint.py` | Describes transient vs confirmed first reports, their later course, and hazard ratios by endpoint |

## Measurement models

| Script | What it does |
|---|---|
| `hmm_two_state.py` | Two-state hidden Markov model with patient report and examiner item; identifiability, bootstrap, fit checks, sensitivity analyses |
| `hmm_two_state_examiner_check.py` | Examiner agreement at transient vs confirmed reports, observed vs model |
| `hmm_three_state.py` | Three-state model (none / early / established), compared with two states; fit checks |
| `hmm_three_state_bootstrap_ceiling.py` | `boot`: bootstrap intervals. `ceiling`: prediction ceiling from the fitted model |
| `hmm_dose_cut.py` | Levodopa dose cut as a covariate on improvement |
| `hmm_by_sex.py` | Sex differences in transitions vs measurement |
| `hmm_onset_covariates.py`, `hmm_onset_covariates_full_adjustment.py` | Female onset effect adjusted for dose per kg and clinical variables; early vs late split |
| `hui_walter.py` | Latent class model with no transition structure (Hui–Walter) |
| `msm_export.py`, `msm_validation_python.py`, `msm_validation_fit.R`, `msm_validation_at_python_estimates.R` | Same model fitted in Python and R `msm` on identical data |

## Pattern mining

| Script | What it does |
|---|---|
| `patterns_items.py` | Pre-levodopa item table, discovery / validation split, fixed-horizon outcomes |
| `patterns_rules.py` | Class association rules (FP-growth), productivity filter, FDR, validation |
| `patterns_audit.py`, `patterns_audit_reporting_and_saa.py` | Post hoc audit: adjustment for clinical variables, examiner-observed outcome, SAA batch effects |
| `patterns_sequences.py` | Ordered first-event sequences after levodopa start |
| `aoi_buc_data.py` | Concept hierarchies shared by AOI and BUC |
| `aoi.py` | Attribute-oriented induction with relevance analysis |
| `buc.py` | BUC iceberg cube and interesting cells |
| `buc_permutation.py` | Permutation test of subgroup structure |

## Trial design

| Script | What it does |
|---|---|
| `enrichment.py` | Out-of-fold risk from the clinical model, calibration, and prevention-trial sizes under enrichment |

## Data location

`pipeline.py` reads PPMI CSV files from `PPMI_DATA_DIR` (default `../data/raw`). Files are
matched by the start of their name, so date stamps can differ.
