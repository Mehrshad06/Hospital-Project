# Data - description, quality and statistical analysis

*[نسخه فارسی / Persian version](README.md)*

This folder contains **no patient data**. It holds the analysis notebooks (executed, with outputs),
aggregate result tables (`tables/`) and figures (`figures/`). The data themselves live outside the
repository (see [`../PROJECT_CONTEXT.md`](../PROJECT_CONTEXT.en.md) and
[`../docs/privacy_and_data_handling.en.md`](../docs/privacy_and_data_handling.en.md)).

| Notebook | Question |
|---|---|
| [`01_inventory_and_quality.ipynb`](01_inventory_and_quality.ipynb) | What do we have, how clean is it, can the decoded DOMINO data be trusted? |
| [`02_cohort_statistics.ipynb`](02_cohort_statistics.ipynb) | Who are the patients? Demographics, severity, risk factors, phenotypes, CPAP effect |
| [`03_events_and_labels.ipynb`](03_events_and_labels.ipynb) | What did the scorers mark, how do events relate to SpO2/arousals, how should labels be defined, how good is DOMINO's automatic scoring? |
| [`04_signals_and_normalization.ipynb`](04_signals_and_normalization.ipynb) | Which signal features carry information, how much is between-patient offset, which normalisation to use, what does an event look like (incl. EEG)? |
| [`05_study_design_and_sample_size.ipynb`](05_study_design_and_sample_size.ipynb) | Learning curve, precision of evaluation, sample size for patient-level models; design decisions |
| [`06_label_audit.ipynb`](06_label_audit.ipynb) | Which nights were really scored by a technician? (DOMINO automatic vs final scoring) |

> **Since the label audit (notebook 06), every analysis uses only the 126 nights that a technician
> actually scored** (12 nights carry DOMINO's untouched automatic analysis instead of technician labels).
> Notebooks 02-05 and all models were re-run on these nights; the numbers below are the re-run values.

---

## 1. Data at a glance

| | Nights | People | Hours |
|---|---:|---:|---:|
| **Exported nights** P01-P25 (EDF + XLSX from DOMINO) | 25 | 25 | 152 |
| **Native DOMINO database** D001-D113 (decoded here) | 113 | 82 | 656 |
| **Total** | **138** | **106** | **808** |
| of which diagnostic nights | 101 | 88 | |
| of which CPAP/BiPAP titration nights | 37 | 29 | |
| nights with the hospital's clinical report (`.erg`) | 96 | | |
| **scored by a technician - used for all analyses** (notebook 06) | **126** | **104** | **763** |
| of which diagnostic / titration | 92 / 34 | 85 / 29 | |

* One person appears in both sources (P02 is the titration night of a person whose diagnostic nights are D085-D087).
* Two hardware montages (diagnostic M1/M2 set-up; older titration set-up with A1/A2 and CPAP channels,
  no thermistor). All channels are mapped to one canonical set (`src/sleeplab/channels.py`).
* The previous version of the project used only the 25 exported nights. Decoding the native database
  (`docs/domino_export_and_formats.en.md`) multiplied the data 5.5× (17 518 → 96 916 epochs of 30 s).

### What each source file contains

| Source | Content | Role |
|---|---|---|
| EDF (`Export Raw Data`) / `.fes` | raw signals: EEG ×6, EOG ×2, chin + leg EMG, ECG, nasal pressure, thermistor, effort belts, snore, SpO2, pulse, position (+ device channels) | **model input** |
| XLSX (`Export Analysis Data`) / `.anl` | scorer-approved events (flow, desaturation, arousal, limb, cardiac, snore), hypnogram | **labels** |
| XLSX analysis trends (FFT bands, obstruction/phase curves, effort events, REM suggestion, ...) | outputs of DOMINO's own detectors, partly edited by the scorer | **excluded** - would leak the answer |
| `.erg` report | demographics, physician's diagnosis, all indices | patient-level statistics & validation |

The EDF ↔ XLSX mapping was first worked out by the team (formerly `Data/diff`): EEG exists only as
raw signal (EDF); sleep staging/FFT/arousal outputs exist only in the analysis export; SpO2, snore,
breathing, heart, EMG, EOG, PLM, position and light exist in both forms. The first exploration of an
exported night (P02, by Anya) already identified it as a PAP-titration study with an imbalanced
stage distribution (few N1 epochs) - both points are handled systematically below.

## 2. Quality and validation (notebook 01)

* **Decoder validation - same night, two routes:** night P01 decoded from the native DOMINO files
  matches its EDF export on all 21 canonical channels (r ≥ 0.997; 19 channels r ≥ 0.9999),
  and its scoring matches the XLSX export event-for-event (139/139 respiratory, 350/350 arousals;
  99.85 % identical stages).
* **Against 96 clinical reports:** AHI recomputed from the decoded scoring vs the AHI printed by
  DOMINO: r = 0.998, ICC 0.998, median difference 0.2 events/h, 96 % within max(2/h, 10 %); total
  sleep time identical. The few outliers are nights edited after the report was generated.
* **Signal quality:** median share of flat (disconnected) epochs < 1 % for EEG/EOG/airflow; leg EMG
  and RIP belts are the least reliable channels; SpO2 is missing in 3-5 % of the night (median).
  71/138 nights have at least one channel with > 20 % flat/missing epochs (mostly one leg sensor).
* **Scoring completeness:** every night has a full hypnogram; 157 957 scored events in total.
* **Label audit (notebook 06): 12 of 138 nights were never reviewed by a technician.** DOMINO keeps its
  automatic analysis next to the final scoring. In 10 native nights the final hypnogram is 100 %
  identical to the automatic one (so no REM at all) and not one automatic respiratory marker was deleted -
  in the 103 reviewed nights the technicians delete a median of 88 markers and change about a third of
  the stages. A fingerprint validated on these nights (no REM + mostly 10-s automatic RERA markers; 7/7
  unreviewed diagnostic nights found, 0 false alarms) flags 2 of the 25 exported nights. In such nights
  most breathing events are labelled RERA, so the "AHI" is ≈ 0 despite up to 90 desaturations per hour.
  These nights are excluded from all training and evaluation (the decision uses file evidence only).
  Effect on the same folds: AHI agreement ICC 0.80 → 0.945, MAE 11.2 → 6.9/h, severity class correct
  78 → 90 %, epoch AUROC 0.891 → 0.921. Where physician reports exist for these nights, their AHI equals
  the unreviewed automatic value - worth checking with the sleep lab.

## 3. The patients (notebook 02; one reviewed diagnostic night per person, n = 84)

| | Value |
|---|---|
| Sex | 78 % men (sex known for 77) |
| Age | median 46 y (IQR 38-57) |
| BMI | median 28.6 kg/m² (known for 59 people) |
| AHI | median 36/h (IQR 18-65), max 152/h |
| Severity | normal 4 % · mild 18 % · moderate 24 % · **severe 55 %** |

* **Referral population:** severe OSA dominates and normal nights are rare. A patient-level
  "OSA yes/no" classifier would be trivial; the useful targets are **AHI and severity**, and the lower
  severity boundaries are the least represented (only 3 people with AHI < 5/h - several apparently
  "normal" nights turned out to be unreviewed automatic scoring, notebook 06).
* **Risk factors (multivariable):** age, BMI and male sex are independent predictors of AHI (OLS on
  log(AHI+1): +2.1 %/year, +7 %/kg·m⁻², men ×2.4; R² = 0.33, n = 58) and of the severity class
  (proportional-odds OR: age 1.05/y, BMI 1.20 per kg/m², male 12.5).
* **SpO2 alone is a weak surrogate here:** the technician's ODI vs AHI ICC 0.58, bias −25/h,
  severity-class accuracy 33 %. Most hypopneas in this lab are scored with an **arousal**, not a desaturation.
* **Phenotypes:** positional OSA 39 %, REM-related OSA 28 %, hypopnea-predominant 83 %,
  central-predominant 0 %.
* **Physician diagnoses (reports):** OSA in almost all; PLMD, insomnia, hypersomnia/narcolepsy,
  "longtime hypoxemia" and others each in only a handful of people → only OSA (and PLM) can be
  studied statistically at present.
* **CPAP works:** in 10 people with both night types, median AHI 61 → 17/h (Wilcoxon p = 0.002).

## 4. Events and labels (notebook 03)

* **Event mix (diagnostic nights):** hypopnea 64 %, obstructive apnea 32 %, central 1.7 %, RERA 1.1 %,
  mixed 0.6 %; median duration 16-20 s.
* **What follows an event:** 81 % of obstructive apneas but only **38 % of hypopneas** are followed
  by a desaturation within 60 s; 87-98 % are followed by an **arousal**, typically 0-5 s after the end.
  SpO2 bottoms out ~15-20 s after the event ends → features need look-ahead context.
* **Where events happen:** N1 60/h, REM 47/h, N2 47/h, N3 23/h; more frequent supine.
* **Label `y_ah`** (≥ 5 s apnea/hypopnea in a 30-s sleep epoch): 38 % positive overall, but **0-98 %
  per night** (median 30 %). The overlap threshold matters (1 s → 42 %, 15 s → 24 %).
* **Epochs are not independent:** lag-1 autocorrelation 0.35, between-night ICC 0.31, mean 565 epochs
  per night → **design effect ≈ 180**; the 51 980 diagnostic sleep epochs carry roughly the information
  of ~300 independent observations.
* **Benchmark - DOMINO's automatic scoring vs the technician:** staging κ = 0.48 (accuracy 64 %);
  apnea epochs sensitivity 0.38, PPV 0.70, κ 0.31. This is what the technicians currently correct by hand.

## 5. Signals, features and normalisation (notebook 04)

* **Strongest single features** (within-night AUROC): look-ahead SpO2 drop, nasal-pressure amplitude
  variability and drop relative to the breathing baseline, thoracic effort drop, heart-rate
  variability; EEG features are weak on their own (single-feature AUROC ≤ 0.6) although the arousal signature is clearly visible in event-locked averages.
* **Between-patient variance:** raw features have a median ICC(1) of ~0.3 (up to ~0.75 for mean
  heart rate or mean SpO2) → large patient/sensor offsets.
* **Normalisation experiment (5-fold CV by person):** per-night z-scoring removes those offsets but
  **lowers performance** (LightGBM AUROC 0.92 → 0.88; logistic regression 0.91 → 0.72), because event
  prevalence varies 0-98 % between nights. **Decision:** baseline-relative features, no per-night
  z-scoring; trees need no scaling, linear models use a global scaler fitted on training folds.
* **The two sources are compatible:** a model trained only on the 18 exported diagnostic nights reaches
  AUROC 0.90 on the DOMINO nights, and 0.90 the other way round.
* **Physiology (event-triggered averages):** airflow collapses at onset; effort falls far more in
  central than in obstructive apneas; SpO2 reaches its minimum ~15-20 s after the end; **heart rate
  (+5 bpm) and EEG beta power jump at the end of the event** - the arousal, i.e. the brain-signal
  signature of apnea.
* **EEG by stage** reproduces the textbook patterns (delta ↑ in N3, alpha ↑ in W, ...); within NREM,
  apnea epochs show significantly less delta and more alpha/beta than normal epochs of the same night.

## 6. Study design (notebook 05)

* **Learning curve:** AUROC 0.88 (5 people) → 0.90 (20) → 0.92 (65). Gains flatten after ~40 people
  for epoch detection; more people are needed mainly for precise evaluation, the normal/mild range and
  rarer disorders.
* **Precision:** the 95 % CI of a test AUROC is ~0.14 wide with 5 test people (the old 80/20 split),
  ~0.06 with 20 and ~0.03 with 80 → always cross-validate over all people.
* **Patient-level models (Riley et al. 2020):** ≥ ~380 people are needed even for 3 predictors → with
  ~90 people, severity is derived from epoch-level models instead of being learned from one row per patient.

## 7. Decisions that follow

| Decision | Evidence |
|---|---|
| Train and evaluate only on nights scored by a technician (126 of 138) | label audit, notebook 06 |
| Split, tune and evaluate by **person**; bootstrap CIs over people | design effect ≈ 180; CI width |
| Primary target: epoch apnea/hypopnea; derived targets: AHI and severity per night | referral cohort; Riley |
| Inputs: raw signals only. EEG/EOG/EMG are used for sleep staging; for event detection they add nothing measurable on top of airflow, effort and SpO2 (EEG alone: AUROC 0.58) | leakage; `Mehrshad/01` ablation |
| Baseline-relative features, no per-night z-scoring | normalisation experiment |
| Heart rate from our own ECG R-peaks; one SpO2 artefact filter for every source | identical features for training and new EDF files |
| Exclude CPAP periods from apnea training, keep them for staging | CPAP effect |
| Benchmarks: DOMINO automatic scoring and SpO2-only ODI | notebooks 02-03 |
| Next data to collect: more nights, especially normal/mild and non-OSA | severity distribution, learning curve |

## 8. Limitations

Single centre and one scoring team (the models learn *this* lab's scoring style); 12 nights without
technician scoring had to be set aside; referral bias;
BMI missing for the exported nights; titration nights recorded with a different montage; central
apneas, mixed apneas and RERAs are rare; age/sex/BMI in the reports contained a few typing errors
(implausible values were set to missing).

## 9. Reproduce

```bash
python scripts/build_dataset.py --workers 6
python scripts/build_features.py
python scripts/audit_labels.py                   # review status of every night -> 2/main/dataset/label_audit.csv
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=py312gpu data/0*.ipynb
```
