# Mehrshad - modelling: apnea detection, AHI / severity, EEG sleep staging, arousals and periodic limb movements

*[نسخه فارسی / Persian version](README.md)*

All notebooks are executed and contain their outputs; result tables are in `results/`, figures in
`figures/`, the trained model bundle in `models/`. Data preparation and the statistical analysis
that motivated every design choice are in [`../data/`](../data/README.en.md).

| Notebook | Content |
|---|---|
| [`01_apnea_detection_models.ipynb`](01_apnea_detection_models.ipynb) | 30-s apnea/hypopnea detection: rule baselines, 6 model families, signal ablation (EEG only, SpO2 only, ...), event types, nested Optuna tuning, calibration, per-person results, SHAP |
| [`02_deep_learning_raw_signals.ipynb`](02_deep_learning_raw_signals.ipynb) | 1D-ResNet on raw 90-s windows (GPU), same folds as 01, ensemble test |
| [`03_ahi_and_severity.ipynb`](03_ahi_and_severity.ipynb) | Per-night AHI and AASM severity class vs the technician, against an automatic ODI and DOMINO's own automatic scoring; nested recalibration |
| [`04_sleep_staging_eeg.ipynb`](04_sleep_staging_eeg.ipynb) | Sleep staging from EEG/EOG/EMG: DOMINO automatic vs YASA (pre-trained) vs our LightGBM vs stacked; automatic total sleep time |
| [`05_final_model_and_inference.ipynb`](05_final_model_and_inference.ipynb) | Final model bundle, EDF-only inference check, **fully automatic AHI, arousal index and PLM index**, leave-one-person-out demo of `scripts/predict_night.py`, model card |
| [`06_arousal_detection_eeg.ipynb`](06_arousal_detection_eeg.ipynb) | EEG-arousal detection (which signals are needed), arousal index per night, and a nested test of whether arousal predictions improve apnea detection |
| [`07_periodic_limb_movements.ipynb`](07_periodic_limb_movements.ipynb) | Second diagnosis from the leg EMG: leg-movement detector (AASM/WASM rule, nested threshold choice), learned PLM count model, PLM index and PLMD range, effect of leg-signal quality |

## How the models are evaluated

* **Data:** 101 diagnostic nights of 88 people for apnea models (55 221 sleep epochs, 36 % with ≥ 5 s
  of apnea/hypopnea); all 138 nights / 106 people for staging (96 343 scored epochs) and arousals;
  the 132 nights with scored leg movements for PLM.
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
| *Poisson + nested isotonic recalibration* | 0.80 (0.64-0.92) | 12.1 | 77 % | 0.70 (0.56-0.82) | 85 % |
| *Poisson + nested log-linear recalibration* | 0.67 (0.52-0.79) | 16.0 | 70 % | 0.66 (0.54-0.78) | 86 % |

Agreement is good but not perfect (limits of agreement ≈ ±40/h) and the estimates are compressed
towards the middle: low AHIs are over-estimated (specificity at 5/h and 15/h is low - only 16 nights
are below 5/h), very high AHIs under-estimated. All learned estimators are far better than DOMINO's
automatic scoring before manual correction.

**Recalibration does not cure the compression.** A mapping learned strictly inside the training folds
(inner CV) has slopes ≈ 1 (0.95-1.17): ~70 training nights do not reveal a stable distortion. The
log-linear mapping makes things worse; the isotonic one keeps ICC 0.80 but only *trades* sensitivity
for specificity at 15/h (0.97 / 0.53 → 0.90 / 0.75). The plain Poisson model stays the main estimator;
the real cure for the low range is more normal and mild nights.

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
| **Fully automatic EEG arousal index** (137 nights) | ICC **0.89**, MAE 8.3/h (0.90 with the technician's sleep time) |
| **Fully automatic PLM index** (131 nights) | ICC **0.94**, MAE 5.7/h; PLMI > 15/h κ 0.68 (sensitivity 0.78, specificity 0.90); legs not flagged as noisy: ICC 0.95, κ 0.72 |
| EDF-only inference path vs training pipeline (25 exported nights) | apnea/staging features (134): median r = 1.00, 93 % r ≥ 0.99, SpO2 features r ≈ 0.95-0.98 (raw oximeter vs DOMINO's cleaned trend); arousal features (25) and leg-movement detector counts (96): all r = 1.000 |
| `predict_night.py` on a person left out of training (P21) | AHI 25.6 vs 20.6/h (both *moderate*), sleep time 339 vs 344 min, staging κ 0.78, EEG arousal index 32.6 vs 27.2/h, PLM index 2.1 vs 0.7/h |

One 1-hour night with only 2 min of scored sleep (D088) has no automatic sleep and is excluded from
the fully automatic indices. The PLMD-range κ is the least stable number: with only 37 PLMD-range
nights it moves between 0.67 and 0.73 when the same model is retrained with a different row order,
while the ICC stays at 0.94.

![Example report of predict_night.py](figures/05_example_report.png)

### 6. EEG arousals (notebook 06; 138 nights, 73 741 sleep epochs)

Notebook 01 showed that brain signals detect apnea only weakly. Arousals, however, are scored *from*
the EEG, and 87 % of hypopneas end with one - so this notebook detects arousals directly and then
tests, strictly nested, whether that helps apnea detection.

| Signals used (LightGBM, CV by person) | AUROC for EEG-arousal epochs (95 % CI) |
|---|---|
| EEG 30-s band powers (as in notebook 01) | 0.705 (0.682-0.729) |
| EEG sub-epoch "jump" features (seconds-long shifts to fast/theta activity) | 0.717 (0.699-0.734) |
| EEG band powers + jump features | 0.764 (0.744-0.785) |
| + EOG / chin EMG | 0.776 (0.757-0.795) |
| + heart rate | 0.775 (0.757-0.793) |
| **all signals (+ respiration, SpO2)** | **0.823** (0.806-0.839) |

* **Arousal index per night** (Poisson count model): from brain + muscle signals alone ICC 0.60; with all
  signals **ICC 0.90** (MAE 7.9/h). Most arousals in these patients are respiratory arousals, so the
  respiratory channels are needed for a usable index.
* **Arousals do not improve apnea detection.** Adding the nested arousal probability (epoch ± 2
  neighbours) to the apnea model changes AUROC by 0.0000 (95 % CI −0.0009 to +0.0008); hypopnea recall
  is unchanged. The respiratory and SpO2 features already contain that information. In this lab
  **EEG's value is sleep staging and arousal scoring, not apnea detection.**

![Arousal detection by signal set](figures/06_arousal_detection.png)

### 7. Periodic limb movements (notebook 07; 132 nights, 29 625 scored leg movements)

The leg EMG of every night supports a second diagnosis. Two approaches, both nested by person:
a **rule-based detector** (`sleeplab.limb`: EMG envelope above the resting level → bilateral merging →
≥ 4 movements 5-90 s apart) whose thresholds are chosen on training people only, and a **learned PLM
count model** (LightGBM Poisson on the detector counts at 16 threshold settings + leg-signal quality +
airflow/SpO2 context).

* **Leg-movement detection:** F1 0.67 (precision 0.59, recall 0.79); the nested threshold choice is
  14 µV above rest in 4 of 5 folds (an interior optimum of the 4-32 µV grid).

| PLM index estimator | ICC (all 132 nights) | MAE (/h) | ICC clean legs (118) | PLMI > 15/h: κ (sens. / spec.) |
|---|---|---|---|---|
| rule, with the technician's respiratory events | 0.67 | 12.4 | 0.88 | 0.75 (1.00 / 0.84) |
| rule, fully automatic | 0.65 | 14.2 | 0.84 | 0.75 (1.00 / 0.84) |
| count model, with the technician's respiratory events | 0.945 | 5.3 | 0.96 | 0.67 (0.81 / 0.88) |
| **count model, fully automatic** (deployed) | **0.943** | **5.5** | **0.96** | 0.67 (0.81 / 0.88) |

* The technician's respiratory scoring (normally used to discard leg movements at the end of a
  breathing event) is **not needed**: the model's airflow/SpO2 context does the same job.
* The rule never misses a PLMD-range night (sensitivity 1.00) but raises more false alarms; the count
  model is far more accurate for the index itself.
* **Signal quality decides:** on 14 nights with a high leg resting level (> 3 µV; noise or ECG
  contamination) neither method works (ICC −0.07 rule, 0.12-0.15 model). `predict_night.py` therefore
  reports the leg resting level and flags such nights for manual review.

![PLM index, fully automatic](figures/07_plm_index.png)

## Use the model on a new night

```bash
python scripts/predict_night.py path/to/night.edf --out prediction/night1
```

Writes `summary.json` (sleep time, sleep architecture, estimated AHI and severity, EEG arousal index,
PLM index with a PLMI > 15/h flag, leg-EMG quality), `epochs.csv` (per-epoch stage and event
probabilities, expected apnea/hypopnea, arousal and PLM counts) and `report.png`. The EDF must be a DOMINO *Export Raw Data*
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
