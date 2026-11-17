"""Predict sleep stages, apnea/hypopnea epochs, AHI and OSA severity, arousal index and PLM index for one
night from its EDF file.

    python scripts/predict_night.py path/to/night.edf --out results/my_night

Writes ``summary.json`` (AHI, severity, sleep time, arousal index, PLM index + leg-signal quality ...),
``epochs.csv`` (per-epoch probabilities and expected event counts) and ``report.png``.  Nothing identifying is written: the EDF header (which contains the patient's name) is
never copied to the output.

Research prototype - not a medical device.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sleeplab.inference import NightPredictor, save_result, json_safe  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("edf", type=Path)
    ap.add_argument("--models", type=Path, default=ROOT / "Mehrshad" / "models")
    ap.add_argument("--out", type=Path, default=Path("prediction"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    res = NightPredictor.load(args.models).predict(args.edf)
    save_result(res, args.out)
    print(json.dumps(json_safe({k: v for k, v in res.summary.items() if k != "channels_found"}), indent=1, allow_nan=False))
    print(f"-> {args.out.resolve()}")


if __name__ == "__main__":
    main()
