"""Central configuration: data locations and global constants.

All paths can be overridden with environment variables so the code runs on any machine.
Raw data never lives inside the repository; only code, documentation and aggregate results do.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------------------
# Data locations (outside the git repository)
# --------------------------------------------------------------------------------------
#: Working data folder. Domino "Export Raw Data" (EDF) + "Export Analysis Data" (XLSX), one numbered folder
#: per night (1..25); every derived data product lives below it as well (dataset/, cache/, private/).
EXPORT_ROOT = Path(os.environ.get("SLEEPLAB_EXPORT_ROOT", r"C:\Me\Hosbital_Rasol\2\main"))
#: Full Domino patient database copied from the hospital PC. READ-ONLY - never write here.
DOMINO_ROOT = Path(os.environ.get("SLEEPLAB_DOMINO_ROOT", r"C:\Me\Hosbital_Rasol\1_dont_edit\00000"))
#: Anonymised, analysis-ready dataset produced by ``scripts/build_dataset.py``.
DATASET_ROOT = Path(os.environ.get("SLEEPLAB_DATASET_ROOT", r"C:\Me\Hosbital_Rasol\2\main\dataset"))
#: Pseudonymisation key (name -> ID) and other identifying material. Never commit.
PRIVATE_ROOT = Path(os.environ.get("SLEEPLAB_PRIVATE_ROOT", r"C:\Me\Hosbital_Rasol\2\main\private"))
#: Large intermediate files (feature tables, caches) that should not go to git.
CACHE_ROOT = Path(os.environ.get("SLEEPLAB_CACHE_ROOT", r"C:\Me\Hosbital_Rasol\2\main\cache"))

REPO_ROOT = Path(__file__).resolve().parents[2]

# --------------------------------------------------------------------------------------
# Scoring constants (AASM)
# --------------------------------------------------------------------------------------
EPOCH_S = 30  # sleep-scoring epoch length in seconds
STAGES = ["W", "N1", "N2", "N3", "R"]  # canonical stage labels
SLEEP_STAGES = ["N1", "N2", "N3", "R"]
AHI_SEVERITY_BINS = [0, 5, 15, 30, float("inf")]  # AASM adult OSA severity cut-offs (events/h)
AHI_SEVERITY_LABELS = ["normal", "mild", "moderate", "severe"]

# --------------------------------------------------------------------------------------
# Canonical channels stored in the anonymised dataset (name -> sampling rate in Hz)
# --------------------------------------------------------------------------------------
EXG_FS = 128  # EEG / EOG / chin EMG / leg EMG
ECG_FS = 256
RESP_FS = 32  # airflow, effort belts, snore envelope
SLOW_FS = 1  # SpO2, heart rate, body position

EEG_CHANNELS = ["F4-M1", "C4-M1", "O2-M1", "F3-M2", "C3-M2", "O1-M2"]
EOG_CHANNELS = ["E1-M2", "E2-M1"]
EMG_CHANNELS = ["CHIN", "LEG_L", "LEG_R"]
EXG_CHANNELS = EEG_CHANNELS + EOG_CHANNELS + EMG_CHANNELS
RESP_CHANNELS = ["FLOW_PRESSURE", "FLOW_THERM", "THORAX", "RIP_THORAX", "RIP_ABDOMEN", "SNORE_ENV"]
SLOW_CHANNELS = ["SPO2", "HR", "POSITION"]
POSITION_CODES = {"Supine": 0, "Left": 1, "Right": 2, "Prone": 3, "Upright": 4, "Unknown": -1}


def ensure_dirs() -> None:
    """Create the local (non-git) output folders if they do not exist."""
    for p in (DATASET_ROOT, PRIVATE_ROOT, CACHE_ROOT):
        p.mkdir(parents=True, exist_ok=True)
