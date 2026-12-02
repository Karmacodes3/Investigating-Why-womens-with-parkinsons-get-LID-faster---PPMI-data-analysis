# Data

**No participant-level data are stored in this repository.** The PPMI Data Use Agreement
prohibits redistribution. To reproduce the analysis you need your own PPMI access.

## Getting the data

1. Register at [ppmi-info.org](https://www.ppmi-info.org) and sign the Data Use Agreement.
2. Log in to the LONI Image and Data Archive (ida.loni.usc.edu) → *Download* → *Study Data*.
3. Download the tables below as CSV and put them, unchanged, in `data/raw/`
   (or anywhere, and set `PPMI_DATA_DIR` to that folder).
4. Download the PPMI Data Dictionary and Code List as well: sentinel codes
   (for example `101` = not applicable in MDS-UPDRS Part IV) are documented only there.

The scripts find each file by the start of its name, so the date stamp in the file name
can differ. Your counts will differ slightly from ours if your pull date differs:
PPMI raw tables are updated daily.

## Tables used

| PPMI table | File used here | Rows | Used for |
|---|---|---|---|
| Participant Status | `Participant_Status_28Aug2026.csv` | 9,126 | cohort, genetic sub-cohort flags, enrolment |
| Demographics | `Demographics_05Sep2026.csv` | 9,119 | sex, birth date |
| LEDD Concomitant Medication Log | `LEDD_Concomitant_Medication_Log_05Sep2026.csv` | 10,158 | levodopa start (time origin), dose |
| MDS-UPDRS Part IV | `MDS-UPDRS_Part_IV__Motor_Complications_05Sep2026.csv` | 11,230 | outcomes |
| MDS-UPDRS Part III | `MDS-UPDRS_Part_III_16Nov2026.csv` | 40,736 | OFF motor score, examiner-observed dyskinesia, Hoehn & Yahr |
| Vital Signs | `Vital_Signs_16Nov2026.csv` | 33,634 | weight |
| Xing Core Lab – Quant SBR | `Xing_Core_Lab_-_Quant_SBR_16Nov2026.csv` | 10,808 | DaTscan binding ratios |
| SAA Biospecimen Analysis Results | `SAA_Biospecimen_Analysis_Results_05Sep2026.csv` | 5,086 | α-synuclein SAA kinetics |
| DTI Regions of Interest | `DTI_Regions_of_Interest_23Oct2026.csv` | 1,200 | nigral diffusion imaging |
| Montreal Cognitive Assessment | `Montreal_Cognitive_Assessment__MoCA__16Nov2026.csv` | 21,524 | MoCA |
| SCOPA-AUT | `SCOPA-AUT_16Nov2026.csv` | 22,739 | autonomic symptoms |

Downloaded but **not used**:

- `Dopamine_Imaging` is the scan administration log and has no binding values.
- `Kinetic_data_for_SAA_Results` holds positive samples only.
- `PPMI_RBD_Sleep_Questionnaire (Online)` is a different instrument from the in-clinic RBDSQ.

## Known gaps in this run

- **The in-clinic REM Sleep Behavior Disorder Questionnaire was not available.** The
  non-motor block is therefore MoCA + SCOPA-AUT only. The code adds the RBDSQ
  automatically if a file named `REM_Sleep_Behavior_Disorder*.csv` is present.
- **The files come from three pull dates** (28 Aug, 5 Sep and 16 Nov 2026, plus 23 Oct for
  DTI). Final results should come from a single pull.

## Checksums

`CHECKSUMS.sha256` lists the SHA-256 of each file used, so you can confirm whether your
copy is identical. It contains file names and hashes only.

```
cd data/raw && sha256sum -c ../CHECKSUMS.sha256
```
