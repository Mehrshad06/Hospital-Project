# Hospital PSG project - automatic sleep-apnea detection, sleep staging, arousals and limb movements

*[نسخه فارسی / Persian version](README.md)*

Machine learning on overnight **polysomnography (PSG)** recorded in a hospital sleep laboratory
(SOMNOmedics SOMNOscreen plus, DOMINO software): detect apneas/hypopneas, estimate the
**apnea-hypopnea index (AHI)** and OSA severity, stage sleep from **EEG**, and estimate the
**arousal index** and the **periodic-limb-movement (PLM) index** - evaluated so that the numbers can be
trusted for a small, single-centre cohort.

> **New here (or an AI assistant)?** Read [`PROJECT_CONTEXT.md`](PROJECT_CONTEXT.en.md) first - it explains
> where every file is, how the data are organised, which decisions were made and why.

## Data

**138 nights from 106 adults (808 h of PSG)**, anonymised - people are referred to only by IDs;
**126 nights / 104 people were scored by a technician** and are used for all models (`data/06`).

* 25 nights exported by the hospital (EDF signals + XLSX scoring), and
* 113 nights decoded directly from the native DOMINO database with our own reader (validated
  sample-for-sample against the EDF export and against 96 clinical reports: AHI r = 0.998).

No patient data are stored in this repository - only code, documentation and aggregate results
([privacy rules](docs/privacy_and_data_handling.en.md)).

## Headline results

All results: 5-fold cross-validation **grouped by person**, 95 % CIs from resampling people.

| Task | Best model | Result | Benchmark |
|---|---|---|---|
| Apnea/hypopnea in 30-s epochs (85 people) | LightGBM on raw-signal features | **AUROC 0.920** (0.903-0.935), κ 0.65 | DOMINO automatic scoring κ 0.31 |
| AHI per night (92 nights) | Poisson event-count model + nested calibration | **ICC 0.95** (0.92-0.97), MAE 6.9 events/h | DOMINO automatic ICC 0.42 |
| OSA severity class (normal / mild / moderate / severe) | same | **87 % correct**, weighted κ 0.86 | DOMINO automatic 38 % |
| Sleep staging, 5 stages (126 nights) | our EEG/EOG/EMG features + YASA | **κ 0.74** (0.71-0.76), 81 % accuracy | DOMINO automatic κ 0.48; YASA alone κ 0.65 |
| **Fully automatic** AHI (staging + events, no technician) | stacked stager + calibrated Poisson model | **ICC 0.956**, severity 87 % correct | - |
| EEG arousal detection (126 nights) | LightGBM, all signals | **AUROC 0.827** (EEG alone 0.704) | - |
| Arousal index per night, fully automatic | Poisson count model | **ICC 0.89** (0.91 with scored sleep), MAE 7.9/h | - |
| **Per-patient diagnosis of sleep disorders**, 80/20 hold-out by person (17 locked test people) | clinical rule on the automatic indices (chosen by CV over 5 learned classifiers) | test AUROC: moderate-to-severe OSA 0.94, severe OSA 1.00, PLMD 0.91, low sleep efficiency 0.98; severity 84 % correct (`Mehrshad/10`) | demographics only: 0.31-0.88 |
| **Uncertainty**: 90 % AHI interval + severity probabilities | conformal residuals, nested | interval right in **92 %** of nights; **74 %** of nights confident with **96 %** correct | - |
| PLM index per night, fully automatic (120 nights) | leg-EMG detector with leg-quality gating + Poisson count model | **ICC 0.93 ± 0.03** over 5 splits (0.89-0.96), MAE ≈ 5/h; PLMI > 15/h κ 0.72 ± 0.04 | rule-based detector ICC 0.71 |

All numbers are from the **126 nights that a technician actually scored**: 12 nights whose "scoring" is
DOMINO's unreviewed automatic analysis were found by a label audit (`data/06`) and excluded - that
alone raised the AHI agreement from ICC 0.80 to 0.94.

Main lessons (details in [`data/README.md`](data/README.en.md) and [`Mehrshad/README.md`](Mehrshad/README.en.md)):

* **The scoring is no longer the bottleneck:** agreement with the technician equals published agreement
  between human scorers of different centres (AHI ICC 0.95). The night-to-night variability of the AHI is
  now the largest source of uncertainty - every result comes with an interval and a confident/borderline flag.
* **Check the labels first.** 12 nights carried DOMINO's unreviewed automatic analysis instead of
  technician scoring (breathing events labelled RERA, AHI ≈ 0 despite heavy desaturation, no REM).
  Removing them improved every model more than any modelling trick (AHI ICC 0.80 → 0.94).
* SpO2 (with look-ahead) and airflow carry most of the information; **EEG alone detects apnea only
  weakly** (AUROC 0.62) but is what makes accurate **sleep staging** and **arousal scoring** possible.
  Adding a nested arousal detector to the apnea model changes nothing (ΔAUROC −0.0002).
* The leg EMG supports a second diagnosis (PLM / PLMD) with no technician input at all. When one leg
  channel is noisy or flat (36 of 120 nights), using only the good leg raises the PLM agreement in
  those nights from ICC 0.58 to 0.74; 9 nights without any usable leg are flagged for manual review.
* With clean labels a nested log-linear AHI recalibration gives a small but significant gain
  (ICC +0.014, CI +0.003 to +0.024) and is used in the final model.
* With ~85 people, gradient boosting beats a deep CNN on raw signals (0.92 vs 0.87), and a whole-night
  sequence model (bi-GRU) does not beat it either (`Mehrshad/08`).
* Per-night z-scoring of features *hurts* (event prevalence ranges 0-98 % between nights).
* An 80/20 split with 5 test patients gives a CI ~0.27 wide - evaluate on everybody with CV.
* The biggest remaining gain is **more nights**, especially normal/mild and non-OSA patients.

## Repository

| Folder | Content |
|---|---|
| [`book/`](book/README.en.md) | literature: 62 references with "why it matters", 37 open-access PDFs, reading path |
| [`data/`](data/README.en.md) | data description, quality, decoder validation, label audit and statistical analysis (notebooks 01-06) |
| [`Mehrshad/`](Mehrshad/README.en.md) | modelling notebooks 01-10 (apnea, deep learning, AHI, staging, final model, arousals, PLM, sequence models and stability, uncertainty and clinical metrics, per-patient disorder diagnosis with an 80/20 hold-out), results, figures, final model bundle |
| [`report/`](report/Hospital_PSG_summary_fa.pdf) | **PDF summary of the whole project (Persian)**, rebuilt from the result tables by `report/build_report.py` |
| [`docs/`](docs/) | [data sources: exactly which raw files are used and why](docs/data_sources.en.md), [sleep-medicine primer](docs/sleep_medicine_primer.en.md), [DOMINO export & file formats](docs/domino_export_and_formats.en.md), [privacy](docs/privacy_and_data_handling.en.md) |
| [`src/sleeplab/`](src/sleeplab/__init__.py) | Python package used by everything (readers, features, evaluation, inference) |
| [`scripts/`](scripts/) | `build_dataset.py`, `build_features.py`, `audit_labels.py`, `train_final_models.py`, `predict_night.py`, `fetch_papers.py` |

## Quick start

```bash
pip install -r requirements.txt
python scripts/build_dataset.py --workers 6      # anonymised dataset (needs the local raw data)
python scripts/build_features.py                 # 30-s epoch features
python scripts/audit_labels.py                   # which nights were scored by a technician
python scripts/train_final_models.py             # final model bundle
python scripts/predict_night.py night.edf --out prediction/   # analyse a new night
```

Notebooks run with the `py312gpu` Jupyter kernel (Python 3.12, PyTorch + CUDA); see
[`PROJECT_CONTEXT.md`](PROJECT_CONTEXT.en.md#6-environment).

## Team

Mehrshad (repository, data pipeline, modelling) · Anya (first PSG/EDF exploration) · Bahar (sleep
signal and stage notes, now in `docs/`) · and the other co-authors of the project proposal.

*Research prototype - not a medical device.*
