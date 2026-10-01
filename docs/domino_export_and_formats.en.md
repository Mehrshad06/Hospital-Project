# DOMINO: exporting data and the native file formats

*[نسخه فارسی / Persian version](domino_export_and_formats.md)*

The hospital records PSG with a **SOMNOmedics SOMNOscreen plus** and scores it in the **DOMINO**
software (version 3.0). Data reach us in two ways; this page documents both.

## A. Exporting a night from DOMINO (what the technicians did)

1. Open the recording, then **File → Export Raw Data** → EDF.  
   → one `.edf` file with every raw channel (43 channels in the titration montage, 41 in the
   diagnostic montage). These are the *model inputs*.
2. **File → Export Analysis Data → Data** → choose **Excel Export**, **Complete Recording**, tick all
   channels, **Export**.  
   → one `.xlsx` workbook with one sheet per analysis channel (sleep profile, flow events, SpO2
   events, arousals, PLM, cardiac events, FFT trends ...). These contain the *scoring* (labels).

| File menu | Export dialog (Excel) |
|---|---|
| ![File menu](images/domino_menu_export.jpg) | ![Export dialog](images/domino_export_dialog_excel.jpg) |

*Screenshots taken at the hospital; the window title and export path were removed because they
contain patient names.* The ASCII variant of the same dialog ([image](images/domino_export_dialog_ascii.jpg))
writes one text file per channel instead of a workbook.

> **Most valuable next step for the project:** export more nights in exactly this way - especially
> patients with *normal* or *mild* results and non-OSA diagnoses, which are under-represented
> (see `data/02` and `data/05`).

## B. The native DOMINO database (decoded by `sleeplab.domino`)

The copy in `1_dont_edit/00000` holds 90 patients / 124 night folders. Nothing is documented by the
vendor; the formats below were reverse-engineered and **validated** (section C).

```
<Surname Firstname.DD.MM.YYYY>/<DD.MM.YYYY>/<session>/
├── <id>.erg            clinical report, UTF-16 "KEY=type;unit;value" (1 100-3 200 keys)
├── <id>.olm            marker list "type;OLE-date;...;text"; first type-1 line = true recording start
├── <name - date>.dt2   multiplexed raw recording (not needed)
└── 0/
    ├── etc/RAWCanal.cfg        channel ids -> names, physical range (calibration), references
    ├── Filter/<id>.fes         one file per channel (see below)
    ├── SchlafProfil/profil.*   hypnogram (30-s records)
    ├── FlowD/flow.*            respiratory events          ├── Spo2/SpO2_Analyse.*   desaturations
    ├── KorrelationMA/MAK.*     arousals                    ├── PLM/plm.*             leg movements
    ├── KardioUSA/Kardio_Analyse.*  cardiac events          ├── Spo2/SpO2_Mittlere.anl  SpO2 trend
    ├── Koerperlage/lage.anl    body position               ├── CPAPDruck/, BIPAPDruck/  titration pressure
    └── scorer/auto/            DOMINO's automatic result before manual editing
```

### `.fes` - signal files
* 26-byte header (uint16 fields: `[1]` high-pass ×100 Hz, `[2]` low-pass, `[3]` notch ×100, `[12]` bytes
  per sample; uint32 at byte 14 = number of samples at the original rate).
* **int16 PCM** (EEG, EOG, EMG, ECG, legs, snore) or **4-bit IMA-ADPCM**, high nibble first, two samples
  per byte (airflow and effort channels).
* Physical value = digital × (max − min) / 65 536, with min/max from `[Calibration]` in `RAWCanal.cfg`.
* EEG/EOG are stored with inverted polarity and nasal pressure with inverted sign relative to the EDF
  export; bipolar derivations (`F4-M1`, chin `EMG1-EMG2`, ...) are rebuilt from the referential channels.
* Sampling rates differ by set-up (EEG 256 or 128 Hz, effort 32 Hz, nasal pressure 256 Hz) and are
  inferred from the sample count and the night length.
* Time base: sample 0 is at the `.olm` start (± 16 ms, ADPCM channels −0.25/−0.04 s); time zero of a night
  is the 30-s scoring boundary at or before that start - exactly what the EDF export uses.

### `.anl / .add / .del` - scoring files
* Header `000000xx\r\n` (65 = events, 66/68 = continuous trend, 67 = discrete states), then 29-byte
  records: start (OLE date, float64) · duration (days, float64) · 4 flag bytes · int32 code · int32 value · 1 byte.
* **Final scoring = automatic `.anl` − deleted `.del` + added `.add`.** The edit files behave like a log
  (a moved event = delete old + add new; intermediate versions may appear only in `.del`), so
  deletions are applied as exact matches first and then to the most-overlapping automatic event.
* The final hypnogram = automatic `profil.anl` overwritten by every epoch in `profil.add` (on titration
  nights the scorer often edited only part of the night).
* Codes (low byte): stages 0 N3 · 1 N2 · 2 N1 · 3 REM · 4 Wake · 5 artefact; flow 1 hypopnea ·
  2 obstructive · 3 central · 4 mixed apnea · 6 body event · 9 RERA; position 0 prone · 1/4 upright ·
  2 left · 3 right · 5 supine; arousal and limb codes are listed in `scripts/build_dataset.py`.
* **Was the night reviewed at all?** Because the automatic analysis is kept, review can be measured: in
  a reviewed night the technician deletes/re-scores most automatic respiratory markers (median 88) and
  corrects about a third of the stages. If `.del`/`.add` change nothing - hypnogram 100 % automatic (no
  REM), every respiratory event an untouched automatic marker (typically 10.0-s RERAs) - the "final"
  scoring is just the automatic analysis. 12 of our 138 nights are like that; `scripts/audit_labels.py`
  flags them and all models ignore them (`data/06`).

### `.erg` - the clinical report
`KEY=type;unit;value` with type 0 text, 1 int, 2 float, 3 duration `hh:mm:ss`, 5 date-time. Contains
demographics (sex, age, BMI - kept), identifying fields (names, birthday, ids - **never copied**),
the physician's free-text diagnosis (converted to codes such as `OSA_severe`, `PLMD`, `insomnia`) and
every index (AHI, OAI, CAI, HI, RDI, ODI, TST, sleep efficiency, latencies ...).

## C. Validation

| Test | Result |
|---|---|
| Night P01 decoded from the native files vs its EDF export | 21/21 canonical channels r ≥ 0.997 (19 of them r ≥ 0.9999), scaling 1.000 |
| Night P01 scoring vs its XLSX export | respiratory 139/139, arousals 350/350 events identical; stages 99.85 % identical |
| 96 nights: AHI recomputed from decoded scoring vs the AHI in DOMINO's report | r = 0.998, ICC 0.998, median difference 0.2 events/h; sleep time identical |

Details and code: [`data/01_inventory_and_quality.ipynb`](../data/01_inventory_and_quality.ipynb).
