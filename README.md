# Simple clinical prediction of levodopa-induced dyskinesia

**Biomarkers, machine learning and measurement in the Parkinson's Progression Markers Initiative (PPMI)**

Does adding biological data improve prediction of levodopa-induced dyskinesia over a model
using routine clinical variables alone? Gerraty et al. (*Front Aging Neurosci* 2023;
15:1076657) reviewed 114 machine-learning studies of PPMI and noted that this comparison is
usually skipped. This repository runs it.

> **Status: provisional.** Results come from PPMI tables pulled between 28 August and
> 16 November 2026, without the in-clinic RBD questionnaire. See [`RESULTS.md`](RESULTS.md) §14
> for what remains before the numbers are final.

## Main findings

- **A six-variable clinical model** (sex, age, OFF motor score, weight, initial dose per kg,
  time to levodopa) predicts dyskinesia with C ≈ 0.66 and good calibration.
- **Biomarkers add nothing meaningful.** DaTscan, α-synuclein SAA, nigral DTI and non-motor
  scores do not improve on it: a gain of 0.05 C-index is excluded in 59 of 60
  modality × outcome × model comparisons.
- **Complex models add nothing either.** Random survival forests, gradient boosting and a
  neural network are equal to or worse than ridge Cox.
- **The test had power.** Planted linear and non-linear signals of that size were recovered.
- **Part of the ceiling is the instrument.** A latent-state model shows MDS-UPDRS Part IV
  misses part of early dyskinesia, costing about 0.05 of C-index. The rest is information
  that baseline data do not carry.
- **The simple model is still useful.** Recruiting the top third of predicted risk would cut a
  dyskinesia-prevention trial by about a third.

Full results, with every caveat: [`RESULTS.md`](RESULTS.md).

## Repository layout

```
ppmi-lid-prediction/
├── README.md                  this file
├── RESULTS.md                 full results with tables and caveats
├── run_all.py                 runs the whole analysis in order
├── requirements.txt           Python packages (pip)
├── environment.yml            conda environment (Python + R/msm)
├── LICENSE                    MIT (code only)
├── CITATION.cff
├── analysis/                  all analysis code (see analysis/README.md)
│   ├── pipeline.py            cohort, outcomes, benchmark, modalities, incremental-value audit
│   ├── multi_model*.py        four model classes
│   ├── synthetic_recovery*.py planted-signal power check
│   ├── outcome_definitions*.py, onset_endpoint.py, landmark.py
│   ├── positive_control.py, noise_ceiling.py, modality_alone.py
│   ├── hmm_*.py, hui_walter.py, msm_*.py/.R   measurement models and validation
│   ├── patterns_*.py, aoi*.py, buc*.py        pattern mining
│   └── enrichment.py          prevention-trial enrichment
├── data/
│   ├── README.md              which PPMI tables, how to download, known gaps
│   ├── CHECKSUMS.sha256       hashes of the files used (no data)
│   └── raw/                   put your PPMI CSV files here (git-ignored)
├── results/
│   ├── README.md              which script made which table
│   └── tables/                aggregate result tables (CSV)
├── docs/
│   ├── CORRECTIONS.md         bugs fixed, findings withdrawn, choices made after seeing results
│   └── history/               project handover and replication guide (superseded, kept for the record)
└── output/                    created by run_all.py (git-ignored)
```

## Reproducing the analysis

1. **Get PPMI access** and download the tables listed in [`data/README.md`](data/README.md).
   No PPMI data are included here; the Data Use Agreement prohibits redistribution.
2. **Install:**
   ```
   conda env create -f environment.yml && conda activate ppmi-lid
   # or: pip install -r requirements.txt   (plus R with the msm package for one validation step)
   ```
3. **Run:**
   ```
   export PPMI_DATA_DIR=/path/to/ppmi/csv     # default: data/raw
   python run_all.py --list                  # see the 11 sections
   python run_all.py                         # everything; several hours on 2 cores
   python run_all.py --only 1 11             # selected sections
   ```
   Outputs and logs go to `output/`.

Counts will differ slightly from ours unless your PPMI pull matches the dates in
`data/README.md`. Check your files against `data/CHECKSUMS.sha256`.

## Design in brief

- **Cohort:** sporadic Parkinson's disease in PPMI, ever on levodopa, at least one MDS-UPDRS
  Part IV assessment after starting it (1,099 patients, 369 dyskinesia events).
- **Time origin:** first levodopa prescription. Every predictor is measured on or before it.
- **Comparison:** clinical benchmark vs benchmark + one biological modality, on identical
  patients and cross-validation folds, with nested tuning and preprocessing fitted inside
  each training fold.
- **Metric:** out-of-fold C-index, with a bootstrap interval on the *difference* and an
  equivalence margin of 0.05.

## Corrections

Earlier versions of this analysis contained errors that produced attractive results. They
are documented in [`docs/CORRECTIONS.md`](docs/CORRECTIONS.md), including several that are
general pitfalls for PPMI: the `101` sentinel in Part IV, "baseline" values measured after
treatment started, and doses double-counted at prescription changeovers.

## Citation

See [`CITATION.cff`](CITATION.cff). A manuscript is in preparation.

## PPMI acknowledgement

Data used in the preparation of this work were obtained from the Parkinson's Progression
Markers Initiative (PPMI) database (www.ppmi-info.org/access-data-specimens/download-data),
RRID:SCR_006431. For up-to-date information on the study, visit www.ppmi-info.org.

PPMI – a public-private partnership – is funded by the Michael J. Fox Foundation for
Parkinson's Research and funding partners, listed at www.ppmi-info.org.

*Check the current required wording on the PPMI website before publishing.*

## Licence

Code: MIT ([`LICENSE`](LICENSE)). PPMI data are not covered and remain subject to the PPMI
Data Use Agreement.
