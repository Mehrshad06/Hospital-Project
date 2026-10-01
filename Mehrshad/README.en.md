# Mehrshad - modelling: apnea detection, AHI / severity and EEG sleep staging

*[نسخه فارسی / Persian version](README.md)*

All notebooks are executed and contain their outputs; result tables are in `results/`, figures in
`figures/`, the trained model bundle in `models/`. Data preparation and the statistical analysis
that motivated every design choice are in [`../data/`](../data/README.en.md).

| Notebook | Content |
|---|---|
| [`01_apnea_detection_models.ipynb`](01_apnea_detection_models.ipynb) | 30-s apnea/hypopnea detection: rule baselines, 6 model families, signal ablation (EEG only, SpO2 only, ...), event types, nested Optuna tuning, calibration, per-person results, SHAP |
| [`02_deep_learning_raw_signals.ipynb`](02_deep_learning_raw_signals.ipynb) | 1D-ResNet on raw 90-s windows (GPU), same folds as 01, ensemble test |
| [`03_ahi_and_severity.ipynb`](03_ahi_and_severity.ipynb) | Per-night AHI and AASM severity class vs the technician, against an automatic ODI and DOMINO's own automatic scoring |
| [`04_sleep_staging_eeg.ipynb`](04_sleep_staging_eeg.ipynb) | Sleep staging from EEG/EOG/EMG: DOMINO automatic vs YASA (pre-trained) vs our LightGBM vs stacked; automatic total sleep time |
| [`05_final_model_and_inference.ipynb`](05_final_model_and_inference.ipynb) | Final model bundle, EDF-only inference check, **fully automatic AHI**, leave-one-person-out demo of `scripts/predict_night.py`, model card |

## How the models are evaluated

* **Data:** 101 diagnostic nights of 88 people for apnea models (55 221 sleep epochs, 36 % with ≥ 5 s
  of apnea/hypopnea); all 138 nights / 106 people for staging (96 343 scored epochs).
* **5-fold cross-validation grouped by person** - no person is ever in training and test data at the
  same time; hyper-parameters are tuned *inside* the training folds.
* **95 % confidence intervals by resampling people** (cluster bootstrap), because epochs of one night
  are strongly correlated (design effect ≈ 180, `data/03`).
* Inputs are features of the **raw signals only** (no DOMINO analysis channels, which would leak the
  scoring).

## Results

### 1. Apnea/hypopnea in 30-s epochs (notebook 01)

| Model | AUROC (95 % CI) | PR-AUC | Sensitivity | Specificity | κ |
|---|---|---|---|---|---|
| **LightGBM** | **0.891** (0.856-0.920) | 0.788 | 0.72 | 0.88 | 0.60 |
| XGBoost | 0.891 (0.856-0.920) | 0.789 | 0.72 | 0.88 | 0.60 |
| Histogram gradient boosting | 0.891 (0.856-0.920) | 0.782 | 0.72 | 0.87 | 0.60 |
| Random forest | 0.881 (0.842-0.912) | 0.756 | 0.68 | 0.88 | 0.58 |
| Extra trees | 0.871 (0.832-0.904) | 0.751 | 0.63 | 0.90 | 0.55 |
| Logistic regression | 0.848 (0.811-0.880) | 0.717 | 0.64 | 0.88 | 0.54 |
| *best rule: airflow < 70 % AND SpO2 drop ≥ 3 %* | - | - | 0.89 | 0.62 | 0.45 |
| *DOMINO automatic scoring (data/03)* | - | - | 0.39 | (PPV 0.71) | 0.32 |

* Nested Optuna tuning changes nothing (0.891 → 0.891): the limit is the data, not the settings.
* Probabilities are well calibrated (Brier 0.129); per-person AUROC median 0.88 (IQR 0.83-0.92).
* Event type (none / hypopnea / obstructive / central): κ 0.59; recall obstructive 0.85,
  hypopnea 0.71, **central 0.03** (only 271 central epochs - too few to learn).

**Which signals matter (ablation, LightGBM):**

| Signals used | AUROC (95 % CI) |
|---|---|
| EEG only ("brain frequencies") | 0.583 (0.539-0.627) |
| EEG + EOG + EMG | 0.652 (0.605-0.693) |
| heart rate + position | 0.650 (0.610-0.693) |
| effort belts only | 0.787 (0.756-0.820) |
| airflow only | 0.815 (0.779-0.852) |
| SpO2 only (with look-ahead) | 0.874 (0.841-0.902) |
| airflow + effort + SpO2 | 0.890 (0.854-0.919) |
| all signals except EEG/EOG/EMG | 0.892 (0.860-0.921) |
| all signals | 0.891 (0.860-0.921) |

**Brain signals alone detect apnea only weakly**, and they add nothing on top of the respiratory
sensors; their value lies in sleep staging (the AHI denominator, notebook 04). SHAP: SpO2 40 %,
airflow 30 %, effort 12 % of the total attribution.

### 2. Deep learning on raw signals (notebook 02)

| Model | AUROC (95 % CI) |
|---|---|
| LightGBM on features | **0.891** (0.856-0.920) |
| 1D-ResNet on raw 90-s windows (8 channels, GPU) | 0.831 (0.794-0.867) |
| mean of both | 0.880 (0.842-0.911) |

The CNN learns the task but is clearly worse with ~90 people, and averaging does not help
(paired Δ = −0.011, CI −0.016 to −0.007). Pre-training on public PSG (NSRR) is the route to
make deep models pay off.

### 3. AHI and severity per night (notebook 03; 101 nights, out-of-fold)

| Estimator | ICC (95 % CI) | MAE (events/h) | Severity class correct | Weighted κ (95 % CI) | AHI ≥ 15 correct |
|---|---|---|---|---|---|
| **Poisson count model** | **0.80** (0.65-0.91) | **11.2** | 78 % | 0.68 (0.54-0.81) | 83 % |
| Probability sum (LightGBM) | 0.74 (0.56-0.90) | 12.2 | **81 %** | **0.71** (0.56-0.84) | 84 % |
| Automatic ODI from raw SpO2 | 0.73 (0.61-0.83) | 14.5 | 69 % | 0.60 (0.48-0.70) | 83 % |
| DOMINO automatic scoring (81 nights) | 0.44 (0.25-0.59) | 23.6 | 43 % | 0.34 (0.22-0.46) | 65 % |

Agreement is good but not perfect (limits of agreement ≈ ±40/h) and the estimates are compressed
towards the middle: low AHIs are over-estimated (specificity at 5/h and 15/h is low - only 16 nights
are below 5/h), very high AHIs under-estimated. All learned estimators are far better than DOMINO's
automatic scoring before manual correction.

### 4. Sleep staging from EEG (notebook 04; 138 nights)

| Stager | Accuracy | Cohen's κ (95 % CI) | Macro F1 |
|---|---|---|---|
| DOMINO automatic (what technicians start from) | 66 % | 0.51 (0.47-0.55) | 0.50 (never finds REM) |
| YASA, pre-trained, no training on our data | 74 % | 0.64 (0.60-0.67) | 0.68 |
| LightGBM on our EEG/EOG/EMG features | 77 % | 0.69 (0.65-0.71) | 0.74 |
| **Stacked: our features + YASA** | **80 %** | **0.73 (0.70-0.75)** | **0.77** |

The stacked stager approaches human inter-scorer agreement (κ ≈ 0.75-0.8 in the literature) and
estimates total sleep time with ICC 0.987 (mean absolute error 10 min).

### 5. Fully automatic pipeline and new patients (notebook 05)

| Check | Result |
|---|---|
| **Fully automatic AHI** - automatic sleep staging + automatic event counting, no technician input (100 nights) | ICC **0.80**, MAE 11.0 events/h, bias −0.3/h, severity class correct **78 %**, weighted κ 0.68 - as good as with the technician's sleep time |
| EDF-only inference path vs training pipeline (25 exported nights, 134 features) | median r = 1.00; 93 % of features r ≥ 0.99; SpO2 features r ≈ 0.95-0.98 (raw oximeter vs DOMINO's cleaned trend) |
| `predict_night.py` on a person left out of training (P21) | AHI 25.6 vs 20.6/h (both *moderate*), sleep time 339 vs 344 min, staging κ 0.78 |

One 1-hour night with only 2 min of scored sleep (D088) has no automatic sleep and is excluded from
the fully automatic AHI.

![Example report of predict_night.py](figures/05_example_report.png)

## Use the model on a new night

```bash
python scripts/predict_night.py path/to/night.edf --out prediction/night1
```

Writes `summary.json` (sleep time, sleep architecture, estimated AHI and severity), `epochs.csv`
(per-epoch stage and event probabilities) and `report.png`. The EDF must be a DOMINO *Export Raw Data*
file; the patient name in the EDF header is never copied. Retrain the bundle with
`python scripts/train_final_models.py`.

> Research prototype, trained on one hospital's scoring - **not a medical device**.

## Previous version (v1)

The first version of this folder (notebooks 01-08, Sept 2026, still available in git history and in
`2/main/00` locally) used the 25 exported nights only and an 80/20 split (5 test people). It reported
a held-out AUROC of ~0.90. With 5 test people that number has a 95 % CI about 0.27 wide (`data/05`),
so it was not wrong but very uncertain. This version uses 5.5× more data, evaluates on all people
with cross-validation and confidence intervals, and arrives at a comparable but now reliable AUROC
of 0.891 (0.856-0.920). The v1 finding that a raw-signal CNN does not beat gradient boosting is confirmed.
