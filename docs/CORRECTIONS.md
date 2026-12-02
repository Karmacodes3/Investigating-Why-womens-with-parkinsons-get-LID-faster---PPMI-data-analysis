# Corrections, withdrawn analyses and pitfalls

Every error below was found by re-checking a result rather than accepting it. Several
produced attractive findings that disappeared once fixed. They are listed so that no one
reintroduces them, and because most are general pitfalls for anyone analysing PPMI.

## Bugs fixed in the code

Marked `[BUG-n]` / `[FIX-n]` in `analysis/pipeline.py` and the scripts named.

| ID | Problem | Effect | Fix |
|---|---|---|---|
| BUG-1 | Dose taken as the **median of prescription lines**, not the sum of concurrent lines | Daily dose understated about 2× (225 vs 450 mg) | Sum concurrently active lines |
| BUG-2 | Dose measured as the **mean over follow-up** | Post-baseline (sometimes post-event) information in the benchmark; correlated 0.185 with follow-up time | Dose active in the first 3 months only (correlation −0.021) |
| BUG-3 | Imputation and scaling **fitted on the whole dataset** | Test-fold values leaked into preprocessing | Fitted inside each training fold |
| BUG-4 | Elastic-net path with `alpha_min_ratio=0.1` | Kept 1 of 9 variables (age); every modality coefficient zero; deltas exactly 0.0000 | Ridge Cox, penalty chosen by nested CV |
| FIX-1 | Levodopa name pattern missed regional brands and misspellings (Dopicar, Nacom, Levocomp, "levadopa", "Sinement", …) | 139 rows missed; 11 patients' time origin up to 5.7 years late (median 3.0); 1 patient excluded | Broader pattern; bare "carbidopa" still excluded |
| FIX-2 | Baseline covariates fell back to the **earliest post-levodopa value** when no earlier value existed | 159–191 patients (15–17%) had "baseline" values measured after treatment began | No fallback; value set to missing |
| FIX-3 | Bootstrap CI used one CV seed while the estimate averaged five | CI and estimate described different quantities | CI averaged over the same seeds; optional refit bootstrap added |
| FIX-4 | Nigral DTI reported in results but absent from the script | Not reproducible | DTI block added (definition is ours; the original was not handed over) |
| FIX-5 | Visits with every outcome item missing or `101` counted as negative | Inflated follow-up (3 visits affected) | Dropped |
| FIX-6 | SAA de-duplication kept an arbitrary baseline row | 844 patients with a 24-h assay row reduced to 762 | Prefer the 24-h assay row; "Inconclusive" set to missing |
| FIX-7 | Age at enrolment and first-ever weight used instead of values at levodopa start | Covariates misaligned with the time origin | Age and weight at levodopa start |
| FIX-8 | COMT-inhibitor rows store dose as text (`LD x 0.33`) and were silently dropped | 549 rows, 259 cohort patients | Computed as factor × concurrent levodopa |
| FIX-9 | Patients first assessed long after starting levodopa enter observation late | 137 patients first assessed > 1 year after levodopa; 11.6% already dyskinetic at that visit vs 4.1% | Flagged; sensitivity analysis without them |
| FIX-10 | **Month-resolution prescription dates double-count doses** on the 1st of a changeover month | 1,443 changeovers in 576 of 930 patients; false dose spikes and false "cuts" | Doses read mid-month (`landmark.py`, `onset_endpoint.py`, `hmm_three_state.py`) |

Other PPMI pitfalls handled in the code:

- **`101` means "not applicable"** in Part IV. Read as a number it becomes a score of 101.
- **Range-filter anthropometrics.** The Vital Signs file contains impossible weights and heights.
- **Two Amprion SAA assays** populate different columns and are confounded with enrolment era.
  Only the 24-h assay is used, and assay run year is checked as a confounder.
- **"Dopamine Imaging" is not the binding-ratio file.** Use *Xing Core Lab – Quant SBR*.
- **Genetic sub-cohorts** (LRRK2, GBA, SNCA and others) are excluded from the sporadic cohort.

## Findings withdrawn after audit

| Finding | Why it was withdrawn |
|---|---|
| "A five-variable Cox model beat every sophisticated model" (early model sweep) | Ran before BUG-1 to BUG-4 were fixed; the Cox arm was the broken one. Replaced by the multi-model arm |
| Early synthetic-recovery placement of the real data | Same over-penalised Cox; linear-only data-generating process. Replaced by `synthetic_recovery.py` |
| Multi-state model: "sex acts on onset but not remission" | 86% of "remissions" were from a score of exactly 1 and 59% relapsed; the strict-threshold check measured severity fluctuation, not remission |
| Proportional putaminal loss | The absolute version did not survive log transformation |
| "Women have less denervation" | The same sex difference is larger in healthy controls; it is constitutional, not disease-related |
| "Transient dyskinesia reports often follow a levodopa reduction" (21% vs 10%, p = 0.007) | Artefact of FIX-10; after the fix 13% vs 7%, p = 0.07 |
| "A levodopa cut speeds improvement in the latent-state model" (rate ratio 1.88, p = 0.03) | Artefact of FIX-10; after the fix 1.60, p = 0.13 |
| "All q ≥ 0.45" for the original incremental-value table | Mathematically inconsistent with two CIs that excluded zero; not reproduced by the corrected pipeline |
| "Four in ten onsets are near-unpredictable noise" | The onset-endpoint analysis showed transient reports are mostly real, mild, intermittent dyskinesia, and most recur |

## Choices made after seeing results

These are disclosed in `RESULTS.md` wherever they apply.

- Equivalence margin of 0.05 C-index, set from the synthetic-recovery test after the first
  corrected run.
- The split of the female onset effect at 2 years, chosen after the by-sex model showed the pattern.
- The transient vs confirmed onset split.
- Exclusion of attributes observed in < 50% of patients from AOI (nigral DTI).
- The BUC permutation check.
