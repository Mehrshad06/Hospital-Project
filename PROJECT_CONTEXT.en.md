# Project context - read this first

*[نسخه فارسی / Persian version](PROJECT_CONTEXT.md)*

A compact briefing for anyone (human or AI assistant) picking up the project. It says **what is
where, how the data are organised, which decisions were made and why, and what to do next**.
Last updated: 2026-10-01.

## 1. Goal

Automatic analysis of hospital polysomnography (PSG) recordings: detect sleep-apnea events,
estimate the apnea-hypopnea index (AHI) and OSA severity, stage sleep from EEG, and estimate the
EEG-arousal index and the periodic-limb-movement (PLM) index - validated so that the numbers can be
trusted for a small, single-centre cohort. Team proposal: `Proposal.pdf`
(outside git, in `2/main/1/test/porpozal`).

## 2. Where everything is

| Location | What | In git? |
|---|---|---|
| `C:\Me\Hospital-Project\` | this repository (GitHub `Mehrshad06/Hospital-Project`, private) | yes |
| `C:\Me\Hosbital_Rasol\1_dont_edit\` | **read-only** originals: `00000` = native DOMINO database (90 patients, 124 night folders, 171 GB), 25 export folders (EDF + XLSX, named by patient) | no |
| `C:\Me\Hosbital_Rasol\2\main\1..25\` | working copy of the 25 exported nights (EDF + XLSX; folder 1 also has the native DOMINO folder of that night) | no |
| `C:\Me\Hosbital_Rasol\2\main\00\` | previous modelling version (v1 notebooks 01-08) - superseded, kept locally | no |
| `C:\Me\Hosbital_Rasol\2\app\` | photos of the DOMINO software at the hospital (contain names - only redacted crops are in `docs/images`) | no |
| `C:\Me\Hosbital_Rasol\2\main\dataset\` | **anonymised dataset** (138 nights, 11 GB), built by `scripts/build_dataset.py`; `label_audit.csv` (review status per night) from `scripts/audit_labels.py` | no |
| `C:\Me\Hosbital_Rasol\2\main\cache\` | `epoch_features.parquet` (96 916 epochs × 155 cols), `arousal_features.parquet`, `plm_counts.parquet`, out-of-fold predictions, YASA probabilities, CNN window tensor (all rebuilt automatically when missing) | no |
| `C:\Me\Hosbital_Rasol\2\main\private\id_key.csv` | the only name ↔ ID link | **never** |

Exactly which raw files are used, and why: [`docs/data_sources.en.md`](docs/data_sources.en.md); the data folder
itself is described in `2\main\DATA_LAYOUT.md`. Paths are set in `src/sleeplab/config.py` and can be overridden with environment variables
`SLEEPLAB_EXPORT_ROOT`, `SLEEPLAB_DOMINO_ROOT`, `SLEEPLAB_DATASET_ROOT`, `SLEEPLAB_PRIVATE_ROOT`,
`SLEEPLAB_CACHE_ROOT`.

## 3. Repository map

```
README.md                 overview + headline results
PROJECT_CONTEXT.md        this file
requirements.txt          pinned environment
book/                     literature: 62 references, 37 open-access PDFs, catalog.csv, reading path
data/                     data analysis notebooks 01-06 (+ figures/, tables/ with aggregate results only)
docs/                     sleep-medicine primer, DOMINO export & file formats, privacy rules
Mehrshad/                 modelling notebooks 01-10, results/, figures/, models/ (final model bundle)
report/                   Persian PDF summary of the whole project + build_report.py (numbers read from the result tables)
scripts/                  build_dataset.py, build_features.py, audit_labels.py, fetch_papers.py,
                          train_final_models.py, predict_night.py
src/sleeplab/             the Python package used everywhere:
    config      paths & constants          domino     native DOMINO reader (.fes/.anl/.erg/.olm)
    export      EDF + XLSX export reader   channels   canonical channels, resampling, ECG heart rate
    dataset     dataset layout & AASM indices   features   30-s epoch features & labels
    evaluate    subject-wise CV, bootstrap CIs, ICC, Bland-Altman   models   model zoo & CV runners
    inference   EDF -> predictions         anonymize  IDs & identifier scan   plotting  figure style
    limb        leg-movement / PLM detector (AASM/WASM rule, threshold grid, per-epoch counts)
    sequence    whole-night bi-GRU (tested in Mehrshad/08, not used in the final models)
    oximetry    ODI3/ODI4, T90, desaturation area, hypoxic burden (Azarbarzin 2019)
    diagnosis   per-patient disorder diagnosis: labels, person-wise 80/20 split, two-stage pipeline (Mehrshad/10)
```

**Documentation convention:** every README/doc exists twice - Persian as the main file (`README.md`,
`docs/x.md`, `PROJECT_CONTEXT.md`, shown on GitHub) and English as `*.en.md`; keep both in sync.
Notebooks, code and figure labels are English.

## 4. Data model

* **IDs:** `Sxxx` person · `P01-P25` exported nights (= folder numbers) · `D001-D113` native DOMINO
  nights (chronological). 138 nights, 106 people; 101 diagnostic nights (88 people), 37 CPAP/BiPAP
  titration nights. Only one person (S068) appears in both sources (P02 = their titration night).
* **Review status (`data/06`):** 12 nights (D063, D085, D087, D088, D090, D092, D094, D105, D107, D109,
  P13, P20) carry DOMINO's untouched automatic analysis instead of technician scoring. They are
  excluded from **all** training and evaluation: `dataset.recordings(reviewed_only=True)` → 126 nights,
  104 people (92 diagnostic nights / 85 people).
* **Time:** every night's time zero is the 30-s scoring boundary at/before the recording start;
  all times are seconds from there (no calendar dates stored).
* **Canonical channels** (per night, `.npy`): `exg` 11 ch @128 Hz (6 EEG, 2 EOG, chin, 2 legs) ·
  `ecg` @256 Hz · `resp` 6 ch @32 Hz (nasal pressure, thermistor, effort, RIP thorax/abdomen, snore
  envelope) · `slow` @1 Hz (SpO2, heart rate from our own ECG R-peak detection, body position).
* **Labels:** scorer-approved events (`events.parquet`) and hypnogram (`hypnogram.parquet`);
  DOMINO's *automatic* scoring is also kept (`events_auto.parquet`, `stage_auto`) as a benchmark.
* **Epoch label** `y_ah` = ≥ 5 s of apnea/hypopnea in a 30-s *sleep* epoch; `n_ah_start` = number of
  events starting in the epoch (AASM counting → AHI).
* **Secondary labels:** `n_arousal_eeg_start` = EEG-scored arousals starting in the epoch (arousal
  index; autonomic/EMG-only arousals are separate DOMINO annotations and not used); `n_plm_ref` =
  technician PLMs (P-Marker = leg movement inside a periodic series) starting in the epoch (PLM index).
  6 nights have no scored leg movements at all and are left out of PLM work.

## 5. Key decisions (and why)

| Decision | Why |
|---|---|
| Decode the native DOMINO database | 25 → 138 nights; validated sample-exact against the EDF export and against 96 clinical reports (AHI r 0.998) |
| Use only nights a technician actually scored (126 of 138) | in 12 nights the "scoring" is DOMINO's automatic analysis (file evidence, `data/06`); removing them raised AHI ICC 0.80 → 0.945 on the same folds |
| Inputs = raw signals only | DOMINO's analysis sheets are derived from the scoring (leakage) |
| Heart rate from our own ECG R-peaks; one SpO2 artefact filter for all sources | training and new-EDF inference see identical features (verified, median r = 1.00) |
| Split / tune / evaluate **by person**, CIs by resampling people | epochs are highly correlated (design effect ≈ 180); 5 test people give a CI 0.27 wide |
| Features relative to each night's breathing baseline, **no per-night z-scoring** | z-scoring lowered AUROC (0.892 → 0.859) because event prevalence ranges 0-98 % between nights |
| Titration periods excluded from apnea training, kept for staging | CPAP suppresses events and changes the airflow signal |
| LightGBM as the main model (apnea, event counts, staging) | best and fastest; a raw-signal CNN (AUROC 0.83) and a CNN+LightGBM ensemble (0.88) were tested and are worse than LightGBM alone (0.89) |
| Indices (AHI, arousal, PLM) from Poisson count models summed over sleep epochs | counts events the AASM way; beats summing probabilities for AHI (ICC 0.80 vs 0.74) |
| Log-linear AHI recalibration fitted on training out-of-fold estimates | nested evaluation on reviewed nights improves ICC from 0.939 to 0.952; final training and inference apply this calibration (`Mehrshad/03`, `scripts/train_final_models.py`) |
| PLM model uses **fully automatic** detector features (no technician respiratory events) | identical accuracy (ICC 0.951 vs 0.952) and works on a new EDF |
| Leg-quality gating: when one leg channel is noisy (> 3 µV) or flat, detect on the other leg only | ICC on the 36 one-leg nights 0.58 → 0.74, overall 0.951 → 0.959; nights without any usable leg (9) are flagged |
| Arousal predictions are **not** fed into the apnea model | strictly nested test: ΔAUROC 0.0000 (CI −0.0009 to +0.0008) |
| Every AHI is reported with a 90 % split-conformal interval and severity-class probabilities (residuals of out-of-fold estimates on other people) | coverage 92 %; 74 % of nights confident with 96 % accuracy, the rest flagged for review (`Mehrshad/09`) |
| Per-patient diagnosis = clinical rule on the automatic indices (no second learned layer) | in a person-wise 80/20 study, CV inside the training people chose the rule over logistic/SVM/RF/LightGBM for every disorder; test AUROC 0.91-1.00 for OSA, PLMD, low sleep efficiency (`Mehrshad/10`) |
| No whole-night sequence model (bi-GRU) | tested on the same folds: worse than LightGBM for apnea epochs and staging, no gain when averaged (`Mehrshad/08`) |

## 6. Environment

* Python: `C:\Users\User\AppData\Local\Programs\Python\Python312\python.exe` (has everything incl.
  torch 2.5.1+cu121 → RTX 4070 GPU). Jupyter kernel `py312gpu`.
* Run notebooks headless: `python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=py312gpu <nb>`.
* Set `PYTHONIOENCODING=utf-8` on Windows.

## 7. How to rebuild everything

```bash
python scripts/build_dataset.py --workers 6      # ~5 min: 2/main/dataset + 2/main/private/id_key.csv
python scripts/build_features.py --workers 8     # ~30 s: 2/main/cache/epoch_features.parquet
python scripts/audit_labels.py                   # review status of every night -> 2/main/dataset/label_audit.csv
# data/01-06 and Mehrshad/01-08 notebooks (in this order; Mehrshad 02 needs 01, 03 needs 01-02,
# 05 needs 03-04, 06 needs 01; 07 needs only the features; 08 needs 01, 03, 04; 09 and 10 need 04)
python report/build_report.py                    # report/Hospital_PSG_summary_fa.pdf
python scripts/train_final_models.py             # Mehrshad/models/sleeplab_models.joblib
python scripts/predict_night.py <night.edf> --out prediction/
python scripts/fetch_papers.py                   # refresh book/
```

## 8. Status and next steps

Current results (126 technician-scored nights; 5-fold CV by person, 95 % CIs over people): apnea epochs
AUROC 0.920 (0.903-0.935); AHI per night ICC 0.95 (Poisson + nested log-linear calibration), severity
class 87 % correct (κw 0.86); sleep staging κ 0.74; **fully automatic AHI** (no technician) ICC 0.956.
EEG alone detects apnea only weakly (AUROC 0.62) and adds nothing on top of respiratory signals; neither
a raw-signal CNN (0.87) nor a whole-night bi-GRU beats LightGBM. EEG arousals: AUROC 0.83 (EEG alone
0.70), fully automatic arousal index ICC 0.89. PLM from the leg EMG with leg-quality gating: PLM index
ICC 0.93 ± 0.03 over 5 splits, PLMI > 15/h κ 0.72 ± 0.04. `predict_night.py` reports all of these plus per-leg signal
quality, a 90 % AHI interval with severity probabilities (74 % of nights confident, 96 % correct),
REM/positional sub-indices and oximetry biomarkers (`Mehrshad/09`). The spread of every headline number
over 5 random splits is in `Mehrshad/08`. Whole picture in Persian: `report/Hospital_PSG_summary_fa.pdf`. Details:
`Mehrshad/README.en.md`.

Open items, in order of value:

1. **More nights** exported from DOMINO (normal/mild OSA and non-OSA disorders are rare: only 8
   diagnostic nights with AHI < 5/h) - `docs/domino_export_and_formats.en.md`.
2. Ask the sleep lab about the 12 nights with unreviewed automatic scoring (`data/06`): if they are
   scored, they become usable (and their reports may need a second look).
3. External validation / pre-training on public PSG (NSRR SHHS/MESA, PhysioNet) - `book/06_tools_and_datasets`.
4. Event-level (second-resolution) detection instead of 30-s epochs; RERA and central-apnea specific models.
5. Leg EMG: 9 nights have no usable leg channel (flat or noisy) - check the sensor set-up of those nights.
6. Other disorders (REM sleep behaviour disorder, narcolepsy) once enough cases exist.
7. A second scorer for a subset of nights to measure inter-rater agreement in this lab.
