"""Train the final models on ALL available data and save one bundle for ``predict_night.py``.

    python scripts/train_final_models.py            # -> Mehrshad/models/sleeplab_models.joblib

Models (settings = those validated with subject-wise CV in Mehrshad/01-07):
  * apnea_clf     LightGBM classifier - P(epoch contains >= 5 s apnea/hypopnea)                (01)
  * apnea_count   LightGBM Poisson    - expected apnea/hypopnea events starting in the epoch (-> AHI, 03)
  * stager        LightGBM 5-class    - W/N1/N2/N3/R from EEG/EOG/EMG features + YASA probabilities (04)
  * arousal_count LightGBM Poisson    - expected EEG arousals starting in the epoch (-> arousal index, 06)
  * plm_count     LightGBM Poisson    - expected periodic leg movements in the epoch (-> PLM index, 07;
                                        fully automatic detector features, no technician input)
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
from sleeplab import __version__, config, dataset, features, inference, limb, models  # noqa: E402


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
    rec = dataset.recordings(reviewed_only=True)  # nights scored by a technician only (data/06)
    F = pd.read_parquet(config.CACHE_ROOT / "epoch_features.parquet")
    F = F[F.rec_id.isin(rec.rec_id) & ~F.subject_id.isin(args.exclude_subject)]

    D = models.apnea_epochs(F, rec)
    feat = models.feature_columns(D)
    clf = models.make_model("lightgbm").fit(D[feat], D.y_ah)
    cnt = models.poisson_model().fit(D[feat], D.n_ah_start)
    oof = models.oof_night_ahi(D, feat)                       # calibration learned on out-of-fold estimates only
    cal = models.fit_ahi_calibration(oof.to_numpy(), rec.set_index("rec_id").calc_AHI.reindex(oof.index).to_numpy())
    print(f"AHI calibration: log(AHI+1) = {cal['a']:.3f} + {cal['b']:.3f} * log(estimate+1)")
    # residuals of the calibrated out-of-fold estimates -> AHI prediction interval + severity probabilities (Mehrshad/09)
    res = models.ahi_log_residuals(models.apply_ahi_calibration(oof.to_numpy(), cal),
                                   rec.set_index("rec_id").calc_AHI.reindex(oof.index).to_numpy())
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

    # arousal index (all nights, scored sleep epochs)
    AF = dataset.cached_table("arousal_features", features.recording_arousal_table, rec.rec_id)
    A = F[F.is_sleep].merge(AF, on=["rec_id", "epoch"], how="inner")
    acols = models.arousal_columns(A)
    ar_cnt = models.poisson_model().fit(A[acols], A.n_arousal_eeg_start)
    print(f"arousal model: {len(A):,} epochs, {A.subject_id.nunique()} people ({time.time() - t:.0f}s)")

    # PLM index (nights in which the technicians scored leg movements; sleep epochs)
    PT = limb.plm_context(dataset.cached_table(limb.plm_cache_name(), limb.recording_plm_table, rec.rec_id), "rec_id")
    L = F[F.is_sleep].merge(PT[PT.lm_scored], on=["rec_id", "epoch"], how="inner")
    pcols = models.plm_columns(L)
    plm_cnt = models.poisson_model().fit(L[pcols], L.n_plm_ref)
    print(f"PLM model: {len(L):,} epochs, {L.subject_id.nunique()} people ({time.time() - t:.0f}s)")

    bundle = {"apnea_clf": clf, "apnea_count": cnt, "apnea_features": feat, "ahi_calibration": cal,
              "ahi_residuals": res.astype(float).tolist(),
              "stager": stager, "stager_features": scols,
              "arousal_count": ar_cnt, "arousal_features": acols, "plm_count": plm_cnt, "plm_features": pcols,
              "meta": {"version": __version__, "trained": pd.Timestamp.now().isoformat(timespec="seconds"),
                       "apnea_training": {"epochs": int(len(D)), "nights": int(D.rec_id.nunique()), "people": int(D.subject_id.nunique())},
                       "staging_training": {"epochs": int(len(S)), "nights": int(S.rec_id.nunique()), "people": int(S.subject_id.nunique())},
                       "arousal_training": {"epochs": int(len(A)), "nights": int(A.rec_id.nunique()), "people": int(A.subject_id.nunique())},
                       "plm_training": {"epochs": int(len(L)), "nights": int(L.rec_id.nunique()), "people": int(L.subject_id.nunique())},
                       "leg_noisy_rest_uv": limb.NOISY_REST_UV, "leg_gating": limb.GATE_LEGS,
                       "label": "y_ah = >= 5 s of apnea/hypopnea (AASM, technician scoring) in a 30-s sleep epoch",
                       "arousal_label": "EEG-scored arousals (AASM, technician) starting in a 30-s sleep epoch",
                       "plm_label": "technician-scored PLMs (movements of a periodic series) starting in a 30-s sleep epoch",
                       "excluded_subjects": list(args.exclude_subject),
                       "training_nights": "technician-reviewed nights only (scripts/audit_labels.py)"}}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out / "sleeplab_models.joblib", compress=3)
    print(f"saved {out / 'sleeplab_models.joblib'} ({(out / 'sleeplab_models.joblib').stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
