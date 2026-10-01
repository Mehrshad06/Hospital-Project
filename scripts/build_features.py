"""Extract 30-s epoch features + labels for every recording -> CACHE_ROOT/epoch_features.parquet.

    python scripts/build_features.py [--workers 8]
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sleeplab import config, dataset, features  # noqa: E402


def _one(rec_id: str) -> pd.DataFrame:
    warnings.filterwarnings("ignore")
    return features.recording_features(rec_id)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    config.ensure_dirs()
    recs = dataset.recordings()
    ids = recs.rec_id.tolist()
    t = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        frames = list(pool.map(_one, ids))
    df = pd.concat(frames, ignore_index=True)
    out = config.CACHE_ROOT / "epoch_features.parquet"
    df.to_parquet(out, index=False)
    print(f"{len(ids)} recordings, {len(df)} epochs, {df.shape[1]} columns -> {out} ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
