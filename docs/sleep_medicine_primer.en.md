# Sleep-medicine primer for this project

*[نسخه فارسی / Persian version](sleep_medicine_primer.md)*

A short, practical introduction to polysomnography (PSG) for engineers joining the project.
Sections 1 and 2 are an English translation and extension of the team notes by **Bahar**
(formerly `Bahar/basicConcepts.md` and `Bahar/SleepStages.md`); the rest summarises the scoring
rules and terms used throughout this repository. References are in [`../book/`](../book/README.md).

---

## 1. What a PSG records (the channels in our EDF files)

| Signal | Sensor / placement | What it shows | Our canonical channel(s) |
|---|---|---|---|
| **EEG** - electroencephalography | scalp electrodes F (frontal), C (central), O (occipital); odd numbers = left, even = right; referenced to the opposite mastoid M1/M2 (older montage: A1/A2), e.g. `C4-M1` | brain activity → sleep stages, arousals | `F4-M1 C4-M1 O2-M1 F3-M2 C3-M2 O1-M2` |
| **EOG** - electro-oculography | electrodes next to the eyes (E1 left, E2 right) | eye movements → REM sleep, sleep onset (slow rolling eye movements) | `E1-M2 E2-M1` |
| **EMG** - electromyography | chin (submental) and both legs (tibialis) | muscle tone (REM atonia, arousals), leg movements (PLM) | `CHIN LEG_L LEG_R` |
| **ECG** | chest lead II | heart rhythm; heart rate rises at the end of respiratory events | `ECG` (+ derived `HR`) |
| **Airflow** | nasal pressure cannula (`Pressure Flow`), oro-nasal thermistor (`Flow Th.`) | breathing; pressure is best for hypopneas, thermistor for apneas | `FLOW_PRESSURE FLOW_THERM` |
| **Respiratory effort** | inductance belts around thorax and abdomen (RIP), internal effort sensor | whether the patient *tries* to breathe → obstructive vs central | `THORAX RIP_THORAX RIP_ABDOMEN` |
| **Snore** | microphone / pressure-cannula high-frequency component | snoring and breathing sounds | `SNORE_ENV` (envelope) |
| **SpO2 & pulse** | finger pulse oximeter | oxygen saturation; desaturations follow respiratory events | `SPO2` |
| **Body position** | 3-D position sensor on the chest | supine / left / right / prone / upright; OSA is often worse supine | `POSITION` |
| **System channels** | device | light, battery, activity; CPAP device channels (`Flow DVH`, `Pressure D`, `Leak DVH`) on titration nights | not used |

## 2. Sleep stages (AASM)

Sleep is scored in **30-s epochs** into five stages. A healthy night cycles
N1 → N2 → N3 → N2 → REM about 4-6 times; N3 dominates the first half of the night, REM the second.

| Stage | EEG | EOG | Chin EMG | Notes |
|---|---|---|---|---|
| **W** (wake) | fast alpha (eyes closed) / beta | blinks, fast eye movements | high tone | |
| **N1** | alpha replaced by slower theta (4-7 Hz), vertex waves | slow rolling eye movements | lower | transition to sleep; the stage human scorers disagree on most |
| **N2** | theta with **sleep spindles** (11-16 Hz bursts) and **K-complexes** | none | lower than N1 | ~50 % of sleep time |
| **N3** | ≥ 20 % **slow waves** (delta 0.5-2 Hz, > 75 µV) | none | low | deep, restorative sleep; hard to wake from |
| **R** (REM) | low-amplitude mixed frequency, similar to wake | **rapid eye movements** | **atonia** (lowest) | dreaming; muscle paralysis protects against acting out dreams |

## 3. Respiratory events (AASM 2012 rules, Berry et al.)

| Event | Rule |
|---|---|
| **Apnea** | airflow (thermistor) drops ≥ 90 % from baseline for ≥ 10 s |
| - obstructive | effort continues (breathing against a closed airway) |
| - central | no effort for the whole event (no breathing drive) |
| - mixed | starts central, ends obstructive |
| **Hypopnea** (recommended rule) | airflow (nasal pressure) drops ≥ 30 % for ≥ 10 s **and** ≥ 3 % SpO2 desaturation **or** an arousal |
| **RERA** | increasing effort / flattened flow for ≥ 10 s ending in an arousal, not meeting apnea/hypopnea criteria |

**Indices** (per hour of sleep):

* **AHI** = (apneas + hypopneas) / total sleep time (h). An event is counted in the epoch where it starts.
* **RDI** = AHI + RERAs; **ODI** = desaturations ≥ 3 % per hour; **arousal index**; **PLM index**.
* **T90** = % of sleep time with SpO2 < 90 %.
* **OSA severity (adults):** normal < 5, mild 5-15, moderate 15-30, severe ≥ 30 events/h.

In this hospital's scoring most hypopneas are confirmed by an **arousal** rather than by a
desaturation (only ~38 % are followed by a desaturation, ~87 % by an arousal; `data/03`), which is
why EEG and EMG matter for detecting them.

## 4. Other disorders mentioned in the reports

| Disorder | Key PSG finding |
|---|---|
| Periodic limb movement disorder (PLMD) | series of ≥ 4 leg movements 5-90 s apart; PLM index > 15/h in adults |
| Central sleep apnea / Cheyne-Stokes breathing | central apneas, crescendo-decrescendo breathing |
| Insomnia | long sleep latency, low sleep efficiency (diagnosis is clinical, PSG supports it) |
| Narcolepsy / idiopathic hypersomnia | short REM latency (sleep-onset REM), MSLT; EEG-based hypnodensity models (Stephansen 2018) |
| REM sleep behaviour disorder | REM sleep *without* atonia on the chin/limb EMG |
| PAP titration night | CPAP/BiPAP pressure is increased until events disappear - events are suppressed, so these nights are not used to learn event detection |

## 5. Glossary

| Term | Meaning |
|---|---|
| PSG | polysomnography - overnight multi-channel sleep recording |
| Epoch | 30-s scoring window |
| Hypnogram | sequence of sleep stages over the night |
| TST / TIB / SE | total sleep time / time in bed / sleep efficiency = TST / time in bed |
| SL / REML | sleep latency (lights-off → first sleep) / REM latency (sleep onset → first REM) |
| Arousal | abrupt EEG shift to faster frequencies ≥ 3 s (alpha, theta or > 16 Hz) |
| Desaturation | SpO2 fall ≥ 3 % (sometimes 4 %) from baseline |
| Titration | night on CPAP/BiPAP with increasing pressure to find the effective setting |
| κ (Cohen's kappa) | agreement corrected for chance; 0.6-0.8 substantial, > 0.8 almost perfect |
| AUROC / PR-AUC | threshold-free discrimination metrics; PR-AUC is more informative for rare events |
| ICC | intraclass correlation - agreement between two measurements of the same quantity (e.g. AHI) |
