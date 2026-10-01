# Privacy and data handling

*[نسخه فارسی / Persian version](privacy_and_data_handling.md)*

The recordings are clinical data of real patients. The rules below are enforced by the code layout;
please keep them when adding anything to the repository.

## Rules

1. **No patient data in git.** Raw EDF/XLSX/DOMINO files, the anonymised dataset, feature tables,
   per-patient predictions and per-patient clinical tables stay on the local disk (see paths below).
   `.gitignore` blocks the usual file types, but it is not a substitute for checking.
2. **No names anywhere.** People are referred to only by IDs:
   * `Sxxx` - a person (the same person can have several nights),
   * `P01`-`P25` - exported nights (same numbers as the export folders `1`-`25`),
   * `D001`-`D113` - nights decoded from the DOMINO database (chronological order).
3. **The only link between IDs and identities** is `C:\Me\Hosbital_Rasol\2\main\private\id_key.csv`
   (written by `scripts/build_dataset.py`). Never copy it, print it, or commit it.
4. **Never print paths of raw data in notebooks** - the folder and file names contain patient names.
   Load paths through `sleeplab.config` / the key file and do not display them.
5. **EDF headers contain the patient's name and birth date.** `scripts/predict_night.py` never copies
   header fields into its output.
6. **Quasi-identifiers:** age, sex, BMI and recording dates can identify a person in combination.
   Only aggregate statistics go into `data/tables/`; calendar dates are not stored in the dataset at all
   (all times are seconds from the start of the night).
7. **`1_dont_edit` is read-only.** Every derived file goes to `C:\Me\Hosbital_Rasol\2\`.

## Local folders (outside git)

| Path | Content |
|---|---|
| `C:\Me\Hosbital_Rasol\1_dont_edit\` | original copies from the hospital (never modified) |
| `C:\Me\Hosbital_Rasol\2\main\` | working copy of the 25 exported nights (EDF + XLSX) |
| `C:\Me\Hosbital_Rasol\2\main\dataset\` | anonymised dataset (IDs only), built by `scripts/build_dataset.py` |
| `C:\Me\Hosbital_Rasol\2\main\cache\` | feature tables, out-of-fold predictions, YASA outputs |
| `C:\Me\Hosbital_Rasol\2\main\private\` | `id_key.csv` - the pseudonymisation key |

## Checking before a commit

```python
import sys; sys.path.insert(0, "src")
from sleeplab.anonymize import scan_for_identifiers
print(scan_for_identifiers("."))   # {} means no name token of any patient was found
```

The scan reads the private key, looks for every name token in all text files (notebooks included,
embedded images excluded) and reports only file names and counts - never the names themselves.

## History

Before this clean-up two notebooks with patient names in their outputs and a per-epoch patient
data file had been pushed. They were removed from the **entire git history** with `git filter-repo`
on 2026-10-01. Anyone with an older clone should delete it and clone again.
