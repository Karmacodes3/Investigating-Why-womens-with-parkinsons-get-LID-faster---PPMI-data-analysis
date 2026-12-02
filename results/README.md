# Result tables

Aggregate results only: no participant-level rows. Produced by the scripts in `analysis/`
on the PPMI pull described in `data/README.md`. **Provisional** until the open items in
`RESULTS.md` §14 are done.

Groups with fewer than 5 patients are suppressed in `aoi_prime_relations.csv`.

| Table | Script | `RESULTS.md` |
|---|---|---|
| `incremental_value_results_v2.csv` | `pipeline.py` | §3 |
| `incremental_value_results_v2_incident_users.csv` | `pipeline.py` | §3 |
| `multi_model_results.csv` | `multi_model.py`, `multi_model_summary.py` | §4 |
| `synthetic_recovery_results.csv` | `synthetic_recovery.py` | §5 |
| `outcome_arm_benchmark.csv`, `outcome_arm_incremental.csv` | `outcome_definitions.py` | §6 |
| `transient_description.csv`, `endpoint_hazard_ratios.csv` | `onset_endpoint.py` | §6 |
| `landmark_results.csv` | `landmark.py` | §7 |
| `positive_control_results.csv` | `positive_control.py` | §8 |
| `redundancy_results.csv`, `redundancy_feature_overlap.csv` | `modality_alone.py` | §9 |
| `noise_ceiling_results.csv` | `noise_ceiling.py` | §10.1 |
| `hmm_estimates.csv`, `hmm_fit_check.csv` | `hmm_two_state.py` | §10.2 |
| `three_state_estimates.csv` | `hmm_three_state_bootstrap_ceiling.py boot` | §10.2 |
| `three_state_fit_check.csv` | `hmm_three_state.py` | §10.2 |
| `three_state_ceiling.csv` | `hmm_three_state_bootstrap_ceiling.py ceiling` | §10.2 |
| `hui_walter_results.csv` | `hui_walter.py` | §10.3 |
| `three_state_by_sex.csv` | `hmm_by_sex.py` | §11 |
| `three_state_onset_covariates.csv` | `hmm_onset_covariates*.py` | §11 |
| `pattern_rules.csv`, `pattern_sequences_pairs.csv` | `patterns_rules.py`, `patterns_sequences.py` | §12 |
| `aoi_prime_relations.csv` | `aoi.py` | §12 |
| `buc_interesting_cells.csv`, `buc_all_iceberg_cells.csv` | `buc.py` | §12 |
| `enrichment_trial_sizes.csv`, `enrichment_calibration.csv` | `enrichment.py` | §2, §13 |

In `three_state_onset_covariates.csv`, models A–D and G–H use baseline covariates only.
Models E–F use current levodopa per kg and were rerun after the dose-reading fix (FIX-10).
Models A–F use 909 patients; G–H, which add OFF motor score and time to levodopa, use 908.
