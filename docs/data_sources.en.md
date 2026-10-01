# Exactly which raw data are used, and why

*[نسخه فارسی / Persian version](data_sources.md)*

`C:\Me\Hosbital_Rasol\1_dont_edit\` is only read (the code uses `read_bytes` / `read_text` only; nothing is
created or modified there). Every derived data product is in `C:\Me\Hosbital_Rasol\2\main\` (`dataset\`,
`cache\`, `private\`; see `2\main\DATA_LAYOUT.md`).

## 1. Native DOMINO database: `1_dont_edit\00000`

90 patient folders, 124 night folders. 113 nights were decoded; 11 were unusable (8 without a signal
folder, 2 never scored, 1 with fewer than 10 signal files). From each night folder only these files are read:

| File | Content | Why it is needed |
|---|---|---|
| `0/Filter/<k>.fes` + `0/etc/RAWCanal.cfg` | raw signals (6 EEG, 2 EOG, chin EMG, 2 leg EMG, ECG, nasal pressure, thermistor, effort belts, snore) and channel names | **input of every model** |
| `0/Spo2/SpO2_Mittlere.anl` | SpO2 trend | model input (strongest apnea signal) |
| `0/Koerperlage/lage.anl` | body position | model input; positional AHI |
| `*.olm` | true recording start | exact alignment of signals and scoring |
| `0/SchlafProfil/profil.anl` + `profil.add` | automatic hypnogram + technician edits | **sleep-stage labels**, total sleep time, automatic benchmark, label audit |
| `0/FlowD/flow.anl/.add/.del` | respiratory events: automatic analysis + technician additions/deletions | **apnea/hypopnea labels** (= automatic − deleted + added), DOMINO benchmark, detection of unreviewed nights |
| `0/Spo2/SpO2_Analyse.anl/.add/.del` | desaturation events | reference ODI, statistics |
| `0/KorrelationMA/MAK.*` | arousals | **labels of the arousal model** |
| `0/PLM/plm.*` | leg movements / PLM | **labels of the PLM model** |
| `0/KardioUSA/Kardio_Analyse.*`, `0/Snore/snore.*` | cardiac and snore events | descriptive statistics only |
| `*.erg` (and `0/scorer/auto/Results.erg`) | clinical report: age, sex, BMI, physician's diagnosis, indices | patient statistics and **decoder validation** (our AHI vs report: r = 0.998) |
| patient folder name (name + birth date) | - | only to group the nights of one person under one ID (Sxxx); kept only in `private\id_key.csv` |

**Not used:** DOMINO's analysis outputs such as FFT bands, obstruction curves, REM suggestions and DOMINO's
heart-rate analysis (they derive from the scoring and would leak the answer - heart rate is computed from
our own ECG R-peak detection), and all other files.

## 2. The 25 exported nights

For these nights the working copy in `2\main\1..25` (copies of the exports in `1_dont_edit`) is used:

| File | Content | Why |
|---|---|---|
| EDF (`Export Raw Data`) | raw signals (as above + SpO2 and position) | model input; also the format `predict_night.py` takes for a new patient |
| XLSX (`Export Analysis Data`) | scored events, hypnogram, patient data | labels and statistics (DOMINO's analysis trends in the XLSX are not used) |

## 3. Why both sources
* The exports were only 25 nights; the native database multiplied the data 5.5× (138 nights, 106 people).
* Night P01 exists in both sources and showed that our reader reproduces the same signals and the same
  scoring (r ≥ 0.997 on 21 channels, 139/139 respiratory events).
* Only the native database keeps the automatic analysis **next to** the final scoring - this made it
  possible to find the 10 unreviewed nights with direct evidence (`data/06`).
