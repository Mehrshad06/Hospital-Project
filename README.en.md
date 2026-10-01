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

**138 nights from 106 adults (808 h of PSG)**, anonymised - people are referred to only by IDs.

* 25 nights exported by the hospital (EDF signals + XLSX scoring), and
* 113 nights decoded directly from the native DOMINO database with our own reader (validated
  sample-for-sample against the EDF export and against 96 clinical reports: AHI r = 0.998).

No patient data are stored in this repository - only code, documentation and aggregate results
([privacy rules](docs/privacy_and_data_handling.en.md)).

## Headline results

All results: 5-fold cross-validation **grouped by person**, 95 % CIs from resampling people.

| Task | Best model | Result | Benchmark |
|---|---|---|---|
| Apnea/hypopnea in 30-s epochs (88 people) | LightGBM on raw-signal features | **AUROC 0.891** (0.856-0.920), κ 0.60 | DOMINO automatic scoring κ 0.32 |
| AHI per night (101 nights) | Poisson event-count model | **ICC 0.80** (0.65-0.91), MAE 11 events/h | DOMINO automatic ICC 0.44 |
| OSA severity class (normal / mild / moderate / severe) | LightGBM probability sum | **81 % correct**, weighted κ 0.71 | DOMINO automatic 43 % |
| Sleep staging, 5 stages (138 nights) | our EEG/EOG/EMG features + YASA | **κ 0.73** (0.70-0.75), 80 % accuracy | DOMINO automatic κ 0.51; YASA alone κ 0.64 |
| **Fully automatic** AHI (staging + events, no technician) | stacked stager + Poisson model | **ICC 0.80**, severity 78 % correct | - |
| EEG arousal detection (138 nights) | LightGBM, all signals | **AUROC 0.823** (EEG alone 0.705) | - |
| Arousal index per night, fully automatic | Poisson count model | **ICC 0.89** (0.90 with scored sleep), MAE 8.3/h | - |
| PLM index per night, fully automatic (132 nights) | leg-EMG detector + Poisson count model | **ICC 0.94**, MAE 5.7/h; PLMI > 15/h κ 0.68 | rule-based detector ICC 0.65 |

Main lessons (details in [`data/README.md`](data/README.en.md) and [`Mehrshad/README.md`](Mehrshad/README.en.md)):

* SpO2 (with look-ahead) and airflow carry most of the information; **EEG alone detects apnea only
  weakly** (AUROC 0.58) but is what makes accurate **sleep staging** and **arousal scoring** possible.
  Adding a nested arousal detector to the apnea model changes nothing (ΔAUROC 0.0000).
* The leg EMG supports a second diagnosis (PLM / PLMD) with no technician input at all; noisy leg
  channels (14 of 132 nights) are the limit and are flagged for manual review.
* Recalibrating the AHI inside the training folds does not cure its compression towards the middle -
  it only trades sensitivity for specificity.
* With ~90 people, gradient boosting beats a deep CNN on raw signals (0.89 vs 0.83).
* Per-night z-scoring of features *hurts* (event prevalence ranges 0-98 % between nights).
* An 80/20 split with 5 test patients gives a CI ~0.27 wide - evaluate on everybody with CV.
* The biggest remaining gain is **more nights**, especially normal/mild and non-OSA patients.

## Repository

| Folder | Content |
|---|---|
| [`book/`](book/README.en.md) | literature: 62 references with "why it matters", 37 open-access PDFs, reading path |
| [`data/`](data/README.en.md) | data description, quality, decoder validation and statistical analysis (notebooks 01-05) |
| [`Mehrshad/`](Mehrshad/README.en.md) | modelling notebooks 01-07 (apnea, deep learning, AHI, staging, final model, arousals, PLM), results, figures, final model bundle |
| [`docs/`](docs/) | [sleep-medicine primer](docs/sleep_medicine_primer.en.md), [DOMINO export & file formats](docs/domino_export_and_formats.en.md), [privacy](docs/privacy_and_data_handling.en.md) |
| [`src/sleeplab/`](src/sleeplab/__init__.py) | Python package used by everything (readers, features, evaluation, inference) |
| [`scripts/`](scripts/) | `build_dataset.py`, `build_features.py`, `train_final_models.py`, `predict_night.py`, `fetch_papers.py` |

## Quick start

```bash
pip install -r requirements.txt
python scripts/build_dataset.py --workers 6      # anonymised dataset (needs the local raw data)
python scripts/build_features.py                 # 30-s epoch features
python scripts/train_final_models.py             # final model bundle
python scripts/predict_night.py night.edf --out prediction/   # analyse a new night
```

Notebooks run with the `py312gpu` Jupyter kernel (Python 3.12, PyTorch + CUDA); see
[`PROJECT_CONTEXT.md`](PROJECT_CONTEXT.en.md#6-environment).

## Team

Mehrshad (repository, data pipeline, modelling) · Anya (first PSG/EDF exploration) · Bahar (sleep
signal and stage notes, now in `docs/`) · and the other co-authors of the project proposal.

*Research prototype - not a medical device.*
