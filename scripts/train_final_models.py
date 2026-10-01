"""Train the final models on ALL available data and save one bundle for ``predict_night.py``.

    python scripts/train_final_models.py            # -> Mehrshad/models/sleeplab_models.joblib

Models (settings = those validated with subject-wise CV in Mehrshad/01-04):
  * apnea_clf   LightGBM classifier  - P(epoch contains >= 5 s apnea/hypopnea)
  * apnea_count LightGBM Poisson     - expected number of events starting in the epoch (-> AHI)
  * stager      LightGBM 5-class     - W/N1/N2/N3/R from EEG/EOG/EMG features + YASA probabilities
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sleeplab import __version__, config, dataset, inference, models  # noqa: E402


def yasa_all(recs: list[str], n_jobs: int = 8) -> pd.DataFrame:
    """YASA probabilities for every night (cached in CACHE_ROOT)."""
    cache = config.CACHE_ROOT / "yasa_probs.parquet"
    if cache.exists():
        yp = pd.read_parquet(cache)
        if set(recs) <= set(yp.rec_id):
            return yp
    from joblib import Parallel, delayed

    def one(rid):
        warnings.filterwarnings("ignore")
        x, fs, names = dataset.load_signals(rid, "exg", mmap=False)
        return inference.yasa_probabilities(x, names, fs).assign(rec_id=rid)
    yp = pd.concat(Parallel(n_jobs=n_jobs)(delayed(one)(r) for r in recs), ignore_index=True)
    yp.to_parquet(cache, index=False)
    return yp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "Mehrshad" / "models"))
    ap.add_argument("--exclude-subject", nargs="*", default=[], help="leave these people out (for demos)")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    import lightgbm as lgb

    t = time.time()
    rec = dataset.recordings()
    F = pd.read_parquet(config.CACHE_ROOT / "epoch_features.parquet")
    F = F[~F.subject_id.isin(args.exclude_subject)]

    D = models.apnea_epochs(F, rec)
    feat = models.feature_columns(D)
    clf = models.make_model("lightgbm").fit(D[feat], D.y_ah)
    cnt = lgb.LGBMRegressor(objective="poisson", n_estimators=400, learning_rate=0.04, num_leaves=31, min_child_samples=40,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=8).fit(D[feat], D.n_ah_start)
    print(f"apnea models: {len(D):,} epochs, {D.subject_id.nunique()} people ({time.time() - t:.0f}s)")

    yp = yasa_all(rec.rec_id.tolist())
    S = F[F.stage.isin(inference.STAGES)].copy()
    S = inference.staging_table(S, yp, group="rec_id")
    scols = inference.staging_columns(S)
    ys = S.stage.map({s: i for i, s in enumerate(inference.STAGES)}).to_numpy()
    stager = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8,
                                subsample_freq=1, colsample_bytree=0.6, class_weight="balanced", verbose=-1,
                                n_jobs=8).fit(S[scols], ys)
    print(f"stager: {len(S):,} epochs, {S.subject_id.nunique()} people ({time.time() - t:.0f}s)")

    bundle = {"apnea_clf": clf, "apnea_count": cnt, "apnea_features": feat, "stager": stager, "stager_features": scols,
              "meta": {"version": __version__, "trained": pd.Timestamp.now().isoformat(timespec="seconds"),
                       "apnea_training": {"epochs": int(len(D)), "nights": int(D.rec_id.nunique()), "people": int(D.subject_id.nunique())},
                       "staging_training": {"epochs": int(len(S)), "nights": int(S.rec_id.nunique()), "people": int(S.subject_id.nunique())},
                       "label": "y_ah = >= 5 s of apnea/hypopnea (AASM, technician scoring) in a 30-s sleep epoch",
                       "excluded_subjects": list(args.exclude_subject)}}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out / "sleeplab_models.joblib", compress=3)
    print(f"saved {out / 'sleeplab_models.joblib'} ({(out / 'sleeplab_models.joblib').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
