# Mehrshad - modelling: apnea detection, AHI / severity, EEG sleep staging, arousals and periodic limb movements

*[نسخه فارسی / Persian version](README.md)*

All notebooks are executed and contain their outputs; result tables are in `results/`, figures in
`figures/`, the trained model bundle in `models/`. Data preparation and the statistical analysis
that motivated every design choice are in [`../data/`](../data/README.en.md).

> **Label audit (`data/06`):** 12 of the 138 nights were never scored by a technician - their "scoring"
> is DOMINO's untouched automatic analysis (no REM, breathing events labelled as RERA, AHI ≈ 0 despite
> up to 90 desaturations/h). All models are trained and evaluated on the **126 technician-scored nights
> only**. This alone raised the AHI agreement from ICC 0.80 to 0.94 - the earlier errors were largely
> label errors, not model errors. All numbers below are from this re-run.

| Notebook | Content |
|---|---|
| [`01_apnea_detection_models.ipynb`](01_apnea_detection_models.ipynb) | 30-s apnea/hypopnea detection: rule baselines, 6 model families, signal ablation (EEG only, SpO2 only, ...), event types, nested Optuna tuning, calibration, per-person results, SHAP |
| [`02_deep_learning_raw_signals.ipynb`](02_deep_learning_raw_signals.ipynb) | 1D-ResNet on raw 90-s windows (GPU), same folds as 01, ensemble test |
| [`03_ahi_and_severity.ipynb`](03_ahi_and_severity.ipynb) | Per-night AHI and AASM severity class vs the technician, against an automatic ODI and DOMINO's own automatic scoring; nested recalibration |
| [`04_sleep_staging_eeg.ipynb`](04_sleep_staging_eeg.ipynb) | Sleep staging from EEG/EOG/EMG: DOMINO automatic vs YASA (pre-trained) vs our LightGBM vs stacked; automatic total sleep time |
| [`05_final_model_and_inference.ipynb`](05_final_model_and_inference.ipynb) | Final model bundle, EDF-only inference check, **fully automatic AHI, arousal index and PLM index**, leave-one-person-out demo of `scripts/predict_night.py`, model card |
| [`06_arousal_detection_eeg.ipynb`](06_arousal_detection_eeg.ipynb) | EEG-arousal detection (which signals are needed), arousal index per night, and a nested test of whether arousal predictions improve apnea detection |
| [`07_periodic_limb_movements.ipynb`](07_periodic_limb_movements.ipynb) | Second diagnosis from the leg EMG: leg-movement detector (AASM/WASM rule, nested threshold choice), learned PLM count model, leg-quality gating, PLM index and PLMD range |
| [`08_sequence_models_and_stability.ipynb`](08_sequence_models_and_stability.ipynb) | Whole-night sequence model (bi-GRU) vs LightGBM on the same folds; repeated cross-validation (5 random splits) to measure how stable every headline number is |
| [`09_uncertainty_and_clinical_metrics.ipynb`](09_uncertainty_and_clinical_metrics.ipynb) | AHI prediction intervals and severity probabilities (conformal, nested), REM/NREM/positional sub-indices and phenotypes, ODI/T90/desaturation area/hypoxic burden, comparison with published inter-scorer agreement and night-to-night variability |
| [`10_disorder_diagnosis_80_20.ipynb`](10_disorder_diagnosis_80_20.ipynb) | Per-patient diagnosis of sleep disorders (OSA severity, PLMD, hypoxemia, low sleep efficiency, positional / REM-related OSA): person-wise 80/20 hold-out, two-stage pipeline, 6 candidate models, overfitting and leakage checks, 10 repeated splits, many data and result plots |

## How the models are evaluated

* **Data (technician-scored nights only):** 92 diagnostic nights of 85 people for apnea models (51 980
  sleep epochs, 38 % with ≥ 5 s of apnea/hypopnea); 126 nights / 104 people for staging (91 060 scored
  epochs) and arousals; the 120 nights with scored leg movements for PLM.
* **5-fold cross-validation grouped by person** - no person is ever in training and test data at the
  same time; thresholds, hyper-parameters and calibrations are learned *inside* the training folds.
* **95 % confidence intervals by resampling people** (cluster bootstrap), because epochs of one night
  are strongly correlated (design effect ≈ 180, `data/03`); notebook 08 repeats the main evaluations
  with 5 different splits.
* Inputs are features of the **raw signals only** (no DOMINO analysis channels, which would leak the
  scoring).

## Results

### 1. Apnea/hypopnea in 30-s epochs (notebook 01)

| Model | AUROC (95 % CI) | PR-AUC | Sensitivity | Specificity | κ |
|---|---|---|---|---|---|
| **LightGBM** | **0.920** (0.903-0.935) | 0.888 | 0.74 | 0.90 | 0.65 |
| XGBoost | 0.919 (0.903-0.935) | 0.888 | 0.74 | 0.90 | 0.65 |
| Histogram gradient boosting | 0.919 (0.903-0.934) | 0.887 | 0.74 | 0.90 | 0.65 |
| Random forest | 0.910 (0.893-0.927) | 0.877 | 0.71 | 0.91 | 0.63 |
| Logistic regression | 0.907 (0.889-0.923) | 0.872 | 0.71 | 0.91 | 0.64 |
| Extra trees | 0.899 (0.879-0.918) | 0.865 | 0.66 | 0.92 | 0.60 |
| *best rule: airflow < 70 % AND SpO2 drop ≥ 3 %* | - | - | 0.89 | 0.64 | 0.49 |
| *DOMINO automatic scoring (data/03)* | - | - | 0.38 | (PPV 0.70) | 0.31 |

* Nested Optuna tuning changes nothing (0.920 → 0.920): the limit is the data, not the settings.
* Probabilities are well calibrated (Brier 0.111); per-person AUROC median 0.89 (IQR 0.85-0.92).
* Event type (none / hypopnea / obstructive / central): κ 0.63; recall obstructive 0.86,
  hypopnea 0.71, **central 0.03** (only 271 central epochs - too few to learn).

**Which signals matter (ablation, LightGBM):**

| Signals used | AUROC (95 % CI) |
|---|---|
| EEG only ("brain frequencies") | 0.622 (0.581-0.658) |
| heart rate + position | 0.662 (0.618-0.703) |
| EEG + EOG + EMG | 0.692 (0.645-0.736) |
| effort belts only | 0.816 (0.782-0.846) |
| airflow only | 0.838 (0.808-0.869) |
| SpO2 only (with look-ahead) | 0.904 (0.890-0.919) |
| airflow + effort + SpO2 | 0.921 (0.907-0.936) |
| all signals except EEG/EOG/EMG | 0.920 (0.906-0.936) |
| all signals | 0.920 (0.905-0.935) |

**Brain signals alone detect apnea only weakly** and add nothing on top of the respiratory sensors;
their value lies in sleep staging (the AHI denominator, notebook 04) and arousal scoring (notebook 06).
SHAP: SpO2 42 %, airflow 30 %, effort 13 % of the total attribution.

### 2. Deep learning on raw signals (notebook 02)

| Model | AUROC (95 % CI) |
|---|---|
| LightGBM on features | **0.920** (0.903-0.935) |
| 1D-ResNet on raw 90-s windows (8 channels, GPU) | 0.870 (0.845-0.893) |
| mean of both | 0.913 (0.894-0.929) |

The CNN learns the task but is clearly worse with 85 people (paired Δ −0.050, CI −0.064 to −0.037),
and averaging does not help (Δ −0.007, CI −0.012 to −0.003). Pre-training on public PSG (NSRR) is the
route to make deep models pay off.

### 3. AHI and severity per night (notebook 03; 92 nights, out-of-fold)

| Estimator | ICC (95 % CI) | MAE (events/h) | Severity class correct | Weighted κ (95 % CI) | AHI ≥ 15 correct |
|---|---|---|---|---|---|
| **Poisson count model + nested log-linear calibration** (deployed) | **0.95** (0.92-0.97) | **6.9** | 87 % | **0.86** (0.77-0.92) | 91 % |
| Poisson count model | 0.94 (0.91-0.96) | 7.4 | 86 % | 0.84 (0.74-0.92) | 90 % |
| Probability sum (LightGBM) | 0.94 (0.90-0.96) | 7.8 | 87 % | 0.85 (0.75-0.93) | 91 % |
| Poisson + nested isotonic calibration | 0.95 (0.92-0.97) | 7.7 | 84 % | 0.82 (0.72-0.90) | 90 % |
| Automatic ODI from raw SpO2 | 0.82 (0.77-0.87) | 12.3 | 75 % | 0.71 (0.60-0.81) | 89 % |
| DOMINO automatic scoring (74 nights) | 0.42 (0.23-0.58) | 25.8 | 38 % | 0.27 (0.16-0.40) | 62 % |

* Limits of agreement of the Poisson model: −25 to +19/h. The estimates are still slightly compressed
  (specificity at 15/h 0.65 at sensitivity 0.99; only 23 nights below 15/h and 8 below 5/h).
* **Nested log-linear recalibration** has a slope > 1 in every fold (1.09-1.21). It raises ICC
  0.939 → 0.952 (paired Δ +0.014, CI +0.003 to +0.024), reduces the bias from −3.0 to −1.2/h and raises
  specificity at 15/h to 0.78 (sensitivity 0.96); MAE and severity κ improve within noise. It is used
  in the final model. (Before the label audit the slopes were ≈ 1 and recalibration looked useless.)
* All learned estimators are far better than DOMINO's automatic scoring before manual correction.

### 4. Sleep staging from EEG (notebook 04; 126 nights)

| Stager | Accuracy | Cohen's κ (95 % CI) | Macro F1 |
|---|---|---|---|
| DOMINO automatic (what technicians start from) | 64 % | 0.48 (0.45-0.52) | 0.48 (never finds REM) |
| YASA, pre-trained, no training on our data | 75 % | 0.65 (0.61-0.67) | 0.68 |
| LightGBM on our EEG/EOG/EMG features | 77 % | 0.69 (0.66-0.71) | 0.74 |
| **Stacked: our features + YASA** | **81 %** | **0.74 (0.71-0.76)** | **0.78** |

The stacked stager reaches the level of human inter-scorer agreement (κ ≈ 0.75-0.8 in the literature)
and estimates total sleep time with ICC 0.984 (mean absolute error 10 min).

### 5. Fully automatic pipeline and new patients (notebook 05)

| Check | Result |
|---|---|
| **Fully automatic AHI** - automatic sleep staging + automatic event counting + nested calibration, no technician input (92 nights) | ICC **0.956**, MAE 6.7 events/h, bias −1.0/h, severity class correct **87 %**, weighted κ 0.86 - as good as with the technician's sleep time |
| **Fully automatic EEG arousal index** (126 nights) | ICC **0.89**, MAE 7.9/h (0.91 with the technician's sleep time) |
| **Fully automatic PLM index** (120 nights, gated legs) | ICC **0.94**, MAE 5.4/h; PLMI > 15/h κ 0.75 (sensitivity 0.82, specificity 0.93); the 9 nights without a usable leg are flagged |
| EDF-only inference path vs training pipeline (23 exported nights) | apnea/staging features (134): median r = 1.00, 93 % r ≥ 0.99, SpO2 features r ≈ 0.95-0.98 (raw oximeter vs DOMINO's cleaned trend); arousal features (25) and leg-movement detector counts (96): all r = 1.000 |
| `predict_night.py` on a person left out of training (P21) | AHI 24.6 vs 20.6/h (both *moderate*), sleep time 341 vs 344 min, staging κ 0.78, EEG arousal index 32.5 vs 27.2/h, PLM index 2.2 vs 0.7/h |

The same PLM model reaches ICC 0.959 in notebook 07 and 0.941 here - only the order of the training
rows differs, which changes LightGBM's random subsampling. Notebook 08 quantifies this variation.

![Example report of predict_night.py](figures/05_example_report.png)

### 6. EEG arousals (notebook 06; 126 nights, 69 799 sleep epochs)

Notebook 01 showed that brain signals detect apnea only weakly. Arousals, however, are scored *from*
the EEG, and 87 % of hypopneas end with one - so this notebook detects arousals directly and then
tests, strictly nested, whether that helps apnea detection.

| Signals used (LightGBM, CV by person) | AUROC for EEG-arousal epochs (95 % CI) |
|---|---|
| EEG 30-s band powers (as in notebook 01) | 0.704 (0.681-0.724) |
| EEG sub-epoch "jump" features (seconds-long shifts to fast/theta activity) | 0.719 (0.701-0.737) |
| EEG band powers + jump features | 0.765 (0.744-0.784) |
| + EOG / chin EMG | 0.780 (0.761-0.797) |
| + heart rate | 0.779 (0.760-0.797) |
| **all signals (+ respiration, SpO2)** | **0.827** (0.809-0.845) |

* **Arousal index per night** (Poisson count model): from brain + muscle signals alone ICC 0.64; with all
  signals **ICC 0.91** (MAE 7.5/h). Most arousals in these patients are respiratory arousals, so the
  respiratory channels are needed for a usable index.
* **Arousals do not improve apnea detection.** Adding the nested arousal probability (epoch ± 2
  neighbours) to the apnea model changes AUROC by −0.0002 (95 % CI −0.0010 to +0.0005); hypopnea recall
  is unchanged. In this lab **EEG's value is sleep staging and arousal scoring, not apnea detection.**

![Arousal detection by signal set](figures/06_arousal_detection.png)

### 7. Periodic limb movements (notebook 07; 120 nights, 27 450 scored leg movements)

The leg EMG of every night supports a second diagnosis. Two approaches, both nested by person:
a **rule-based detector** (`sleeplab.limb`: EMG envelope above the resting level → bilateral merging →
≥ 4 movements 5-90 s apart) whose thresholds are chosen on training people only, and a **learned PLM
count model** (LightGBM Poisson on the detector counts at 16 threshold settings + leg-signal quality +
airflow/SpO2 context).

| PLM index estimator | ICC (all 120 nights) | MAE (/h) | ICC, both legs clean (106) | PLMI > 15/h: κ (sens. / spec.) |
|---|---|---|---|---|
| rule, with the technician's respiratory events | 0.66 | 12.3 | 0.88 | 0.78 (1.00 / 0.86) |
| rule, fully automatic | 0.64 | 14.5 | 0.83 | 0.74 (1.00 / 0.84) |
| rule, fully automatic, gated legs | 0.71 | 11.7 | 0.83 | 0.77 (0.97 / 0.87) |
| count model, with the technician's respiratory events | 0.952 | 5.0 | 0.97 | 0.69 (0.79 / 0.91) |
| count model, fully automatic | 0.951 | 5.2 | 0.97 | 0.71 (0.79 / 0.92) |
| **count model, fully automatic, gated legs** (deployed) | **0.959** | **4.6** | **0.97** | 0.73 (0.79 / 0.93) |

* **Leg-movement detection:** F1 0.66 (both legs) / 0.68 (gated); nested threshold 10-14 µV above rest.
* The technician's respiratory scoring is **not needed**: the model's airflow/SpO2 context does the job.
* **Leg-quality gating:** 14 nights have a noisy (> 3 µV) or dead leg channel; in 10 of them the other
  leg is fine. Detecting on the good leg only raises the count model's ICC on these nights from −0.00
  to 0.51 (PLMD κ 0.20 → 0.60) without changing the clean nights. The noise is not ECG (R-peak-locked
  EMG is not raised); a 50 Hz notch made things worse and is not used.
* The 4 nights where **neither leg** is usable stay unreliable; `predict_night.py` reports the resting
  level of each leg and flags them for manual review.

![PLM index, fully automatic](figures/07_plm_index.png)

### 8. Sequence models and stability of the results (notebook 08)

**Whole-night bi-GRU vs LightGBM (same folds, paired):**

| Task | LightGBM | bi-GRU (whole night) | mean of both |
|---|---|---|---|
| apnea epochs, AUROC | **0.920** | 0.912 (Δ −0.007, CI −0.013 to −0.002) | 0.921 (Δ +0.002, CI −0.001 to +0.005) |
| AHI, ICC / severity correct | 0.939 / **86 %** | 0.939 / 80 % | 0.946 / 84 % |
| sleep staging, κ | **0.737** | 0.709 (Δ −0.027, CI −0.043 to −0.015) | 0.739 (Δ +0.003, CI −0.001 to +0.007) |

The sequence model brings nothing measurable with ~100 people; LightGBM with ±2 epochs of context
stays the final model.

**Repeated cross-validation (5 different random splits of the people):**

| Metric | mean ± SD (min-max) |
|---|---|
| apnea epoch AUROC | 0.920 ± 0.001 (0.919-0.922) |
| AHI ICC (uncalibrated Poisson) | 0.945 ± 0.003 (0.942-0.950) |
| AHI MAE (/h) | 7.1 ± 0.3 (6.8-7.5) |
| severity class correct | 89 ± 1 % (87-90 %) |
| staging κ | 0.737 ± 0.003 (0.734-0.740) |
| arousal index ICC | 0.913 ± 0.003 (0.911-0.918) |
| PLM index ICC | 0.93 ± 0.03 (0.89-0.95) |
| PLMI > 15/h κ | 0.72 ± 0.04 (0.68-0.75) |

All main results move by less than 0.01 with the split; only the PLM numbers vary noticeably (few
PLMD-range nights), so small differences between PLM results are not meaningful.

### 9. Uncertainty, clinical sub-indices and oximetry biomarkers (notebook 09)

Methods from `book/`: calibration (Van Calster 2019), metrics beyond the AHI (Malhotra 2021), hypoxic
burden (Azarbarzin 2019), oximetry biomarkers (Levy 2021); split-conformal prediction intervals. All nested.

| Result (fully automatic, 92 nights) | Value |
|---|---|
| 90 % AHI interval contains the technician's AHI | **92 %** of nights (median width 36/h) |
| severity-class probabilities | well calibrated, Brier 0.17 |
| **confident nights** (top class probability ≥ 0.8) | **74 %** of nights, **96 % correct**; the other 26 % (63 % correct) are flagged *borderline* |
| REM / NREM / supine / non-supine AHI | ICC 0.90 / 0.96 / 0.94 / 0.95 |
| positional OSA / REM-related OSA (suggestions) | κ 0.60 / 0.43 |
| oximeter-only desaturation area vs event-based hypoxic burden | ICC 0.97 |

**Context:** agreement with the technician matches or exceeds published agreement *between* human
scorers (AHI ICC 0.956 vs 0.95; 5-stage κ 0.74 vs 0.63; arousal index ICC 0.89 vs 0.68; Magalang 2013). In
the 6 people with ≥ 2 technician-scored nights the technician's own AHI differed between nights by a median
17/h - the single night, not the scoring, is now the largest source of diagnostic uncertainty.

![AHI with 90 % interval and calibration of the class probabilities](figures/09_ahi_uncertainty.png)

### 10. Diagnosing sleep disorders per patient: 80/20 hold-out (notebook 10)

80/20 split **by person** (68 training / 17 test people, stratified by OSA severity and PLMD); all signal
models are retrained on the training people (out-of-fold features for them), candidate diagnosis models
are compared by repeated CV inside the training people only, and the locked test set is evaluated once.
One night with 1 min of sleep (D004) cannot be diagnosed and is excluded. Too rare to model: insomnia (6),
narcolepsy (2), hypersomnia (2), central apnea (5).

| Disorder | test nights (positive) | **selected model** test AUROC (95 % CI) | sens. / spec. | best learned classifier | demographics only | selected, 10 other 80/20 splits |
|---|---|---|---|---|---|---|
| Moderate-to-severe OSA | 19 (14) | **0.94** (0.81-1.00) | 0.93 / 0.60 | 0.91 (random forest) | 0.56 | 0.98 ± 0.03 |
| Severe OSA | 19 (10) | **1.00** (1.00-1.00) | 1.00 / 1.00 | 1.00 (LightGBM) | 0.71 | 1.00 ± 0.01 |
| PLMD range | 19 (6) | **0.91** (0.76-1.00) | 0.67 / 0.85 | 0.89 (SVM (RBF)) | 0.58 | 0.97 ± 0.03 |
| Sleep-related hypoxemia | 19 (7) | **1.00** (1.00-1.00) | 1.00 / 1.00 | 1.00 (LightGBM) | 0.88 | 1.00 ± 0.01 |
| Low sleep efficiency | 19 (11) | **0.98** (0.88-1.00) | 1.00 / 0.88 | 0.98 (SVM (RBF)) | 0.31 | 0.96 ± 0.04 |
| Positional OSA | 15 (5) | **0.80** (0.50-1.00) | 0.60 / 0.80 | 0.76 (LightGBM) | 0.66 | 0.89 ± 0.06 |
| REM-related OSA | 8 (2) | **1.00** (1.00-1.00) | 1.00 / 0.83 | 0.92 (random forest) | 0.17 | 0.89 ± 0.08 |

* **Model selection:** for every disorder cross-validation chose the **clinical rule on
  the automatic indices** (e.g. AHI ≥ 15 on the calibrated automatic AHI) over logistic regression, SVM,
  random forest and LightGBM trained on 23 night-level features: with ~70 training nights a second learned
  layer adds noise, not information. Demographics alone (age, sex, BMI) are not enough.
* **OSA severity (4 classes), test:** 84% correct, weighted κ 0.85 (0.67-1.00), never off by
  two classes (best learned model: LightGBM regression + thresholds, κ 0.80); over 10 other splits
  88% ± 6% correct.
* **Overfitting / bug checks:** shuffled labels give chance-level CV AUROC (permutation test, p = 0.005);
  test nights behave like the out-of-fold training nights in stage 1 (no leakage); CV and test AUROC agree for
  the selected models; flexible models show 0.05-0.18 in-sample optimism, which is why only CV/test numbers
  are reported. With 19 test nights the CIs are wide - the repeated splits show the realistic spread.
* REM-related OSA had only 8 evaluable test nights - not interpretable. Hypoxemia is close to a direct
  measurement (T90 from the same oximeter), so its near-perfect AUROC is expected.

![Test ROC curves](figures/10_test_roc.png)
![Diagnosis panel of the test nights](figures/10_test_patient_panel.png)

## Use the model on a new night

```bash
python scripts/predict_night.py path/to/night.edf --out prediction/night1
```

Writes `summary.json` (a **diagnosis panel** - moderate-to-severe / severe OSA with probability, PLMD range, sleep-related
hypoxemia, low sleep efficiency, positional / REM-related OSA suggestions - plus sleep time, sleep architecture, estimated AHI (calibrated; the uncalibrated value
is kept) with a 90 % interval, severity class with class probabilities and a *confident / borderline* flag,
REM / NREM / supine / non-supine AHI with phenotype suggestions, ODI3 / ODI4 / T90 / desaturation area,
EEG arousal index, PLM index with a PLMI > 15/h flag, leg-EMG quality per leg),
`epochs.csv` (per-epoch stage and event probabilities, expected apnea/hypopnea, arousal and PLM counts)
and `report.png`. The EDF must be a DOMINO *Export Raw Data* file; the patient name in the EDF header
is never copied. Retrain the bundle with `python scripts/train_final_models.py`.

> Research prototype, trained on one hospital's scoring - **not a medical device**.

## Previous version (v1)

The first version of this folder (notebooks 01-08, Sept 2026, still available in git history and in
`2/main/00` locally) used the 25 exported nights only and an 80/20 split (5 test people). It reported
a held-out AUROC of ~0.90. With 5 test people such a number is only known to within about ±0.07
(`data/05`). This version uses 5× more technician-scored data, evaluates on all people with
cross-validation and confidence intervals, and arrives at a reliable AUROC of 0.920 (0.903-0.935).
The v1 finding that a raw-signal CNN does not beat gradient boosting is confirmed.
