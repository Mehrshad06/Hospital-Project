"""Model zoo, feature groups and subject-wise cross-validation runners."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import evaluate

META_COLS = ["rec_id", "subject_id", "cohort", "epoch", "stage", "stage_auto", "on_cpap", "time_h", "is_sleep"]

# feature group -> column-name prefixes (context copies *_lag1/_lead1 ... belong to the same group)
FEATURE_GROUPS = {
    "airflow": ("flow_pressure_", "flow_therm_"),
    "effort": ("thorax_", "rip_thorax_", "rip_abdomen_", "rip_thorax_abdomen"),
    "snore": ("snore_",),
    "spo2": ("spo2_",),
    "heart_rate": ("hr_",),
    "position": ("pos_",),
    "eeg": ("eeg_",),
    "eog_emg": ("eog_", "emg_"),
}


def label_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(("ov_", "y_")) or c == "n_ah_start"]


def feature_columns(df: pd.DataFrame, groups: list[str] | None = None) -> list[str]:
    cols = [c for c in df.columns if c not in META_COLS and c not in label_columns(df)]
    if groups is None:
        return cols
    prefixes = tuple(p for g in groups for p in FEATURE_GROUPS[g])
    return [c for c in cols if c.startswith(prefixes)]


def arousal_columns(df: pd.DataFrame) -> list[str]:
    """Features of the arousal model ("all signals" set of Mehrshad/06): 30-s EEG/EOG/EMG features, the
    sub-epoch jump features ``ar_*`` (EEG, chin EMG, heart rate), heart rate and the respiratory signals."""
    own = [c for c in df.columns if c.startswith(("eeg_", "ar_fast_", "ar_theta_", "ar_logpow_", "ar_emg_", "eog_", "emg_",
                                                  "hr_", "ar_hr_"))]
    return own + feature_columns(df, ["airflow", "effort", "snore", "spo2", "position"])


def plm_columns(df: pd.DataFrame) -> list[str]:
    """Features of the PLM count model (Mehrshad/07): detector counts at every threshold (+-2 epoch context),
    leg-signal quality and airflow/SpO2 context (to recognise movements caused by breathing events)."""
    det = [c for c in df.columns if c.startswith(("lm_", "plm_"))]
    return det + ["leg_rest_uv", "emg_leg_l_log_rms", "emg_leg_r_log_rms"] + feature_columns(df, ["airflow", "spo2"])


def poisson_model(seed: int | None = None):
    """LightGBM Poisson count model used for AHI, arousal index and PLM index (settings validated in 03/06/07)."""
    import lightgbm as lgb
    return lgb.LGBMRegressor(objective="poisson", n_estimators=400, learning_rate=0.04, num_leaves=31, min_child_samples=40,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, verbose=-1, n_jobs=8, random_state=seed)


def fit_ahi_calibration(est, ref) -> dict:
    """Log-linear recalibration log(AHI+1) = a + b*log(est+1), fitted on out-of-fold estimates of training
    nights only (Mehrshad/03: slope > 1 in every fold, i.e. the raw estimate is compressed)."""
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    ok = np.isfinite(est) & np.isfinite(ref)
    b, a = np.polyfit(np.log1p(est[ok]), np.log1p(ref[ok]), 1)
    return {"a": float(a), "b": float(b)}


def apply_ahi_calibration(est, cal: dict | None):
    if not cal:
        return est
    return np.clip(np.expm1(cal["a"] + cal["b"] * np.log1p(np.asarray(est, float))), 0, None)


SEVERITY_EDGES = (5.0, 15.0, 30.0)
SEVERITY_CLASSES = ("normal", "mild", "moderate", "severe")


def ahi_log_residuals(est, ref) -> np.ndarray:
    """log(AHI+1) - log(estimate+1) of out-of-fold (calibrated) estimates on training nights."""
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    ok = np.isfinite(est) & np.isfinite(ref)
    return np.log1p(ref[ok]) - np.log1p(est[ok])


def ahi_interval(est, residuals, alpha: float = 0.10):
    """Split-conformal prediction interval for the AHI (Vovk et al.; Angelopoulos & Bates 2021), on the log
    scale: residuals of out-of-fold estimates of *other* people, finite-sample (n+1) correction.
    Returns (low, high)."""
    r = np.sort(np.asarray(residuals, float))
    n = len(r)
    k_lo = int(np.floor((n + 1) * alpha / 2)) - 1
    k_hi = int(np.ceil((n + 1) * (1 - alpha / 2))) - 1
    q_lo = r[k_lo] if k_lo >= 0 else -np.inf
    q_hi = r[k_hi] if k_hi < n else np.inf
    e = np.log1p(np.asarray(est, float))
    return np.clip(np.expm1(e + q_lo), 0, None), np.expm1(e + q_hi)


def severity_probabilities(est, residuals) -> np.ndarray:
    """P(normal, mild, moderate, severe) per estimate: the share of out-of-fold residuals that would put the
    true AHI in each class (empirical predictive distribution). Shape [n, 4]."""
    e = np.log1p(np.atleast_1d(np.asarray(est, float)))[:, None]
    vals = np.expm1(e + np.asarray(residuals, float)[None, :])
    cls = np.digitize(vals, SEVERITY_EDGES)
    return np.stack([(cls == k).mean(1) for k in range(4)], 1)


def oof_night_ahi(D: pd.DataFrame, feat: list[str], n_splits: int = 5, seed: int = 0) -> pd.Series:
    """Out-of-fold per-night AHI (Poisson count model, scored sleep time) for the nights in ``D``."""
    cnt = np.zeros(len(D))
    for tr, te in evaluate.subject_folds(D.subject_id.to_numpy(), n_splits, seed):
        m = poisson_model(); m.fit(D.iloc[tr][feat], D.n_ah_start.iloc[tr]); cnt[te] = m.predict(D.iloc[te][feat])
    g = D.assign(c=cnt).groupby("rec_id")
    return g.c.sum() / (g.size() / 120)


def apnea_epochs(df: pd.DataFrame, recordings: pd.DataFrame) -> pd.DataFrame:
    """Sleep epochs of diagnostic nights without CPAP - the training/evaluation set for apnea models."""
    diag = recordings.loc[recordings.study_type == "diagnostic", "rec_id"]
    return df[df.rec_id.isin(diag) & df.is_sleep & ~df.on_cpap].reset_index(drop=True)


def make_model(name: str, seed: int = 0, **kw):
    """Factory for the classifiers compared in the notebooks."""
    import lightgbm as lgb
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if name == "logistic":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
    if name == "random_forest":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(n_estimators=300, min_samples_leaf=20, max_features="sqrt",
                                                    n_jobs=8, random_state=seed))
    if name == "extra_trees":
        return make_pipeline(SimpleImputer(strategy="median"),
                             ExtraTreesClassifier(n_estimators=300, min_samples_leaf=20, max_features="sqrt",
                                                  n_jobs=8, random_state=seed))
    if name == "hist_gb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                              random_state=seed)
    if name == "lightgbm":
        params = dict(n_estimators=400, learning_rate=0.04, num_leaves=31, min_child_samples=40, subsample=0.8,
                      subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, random_state=seed, verbose=-1, n_jobs=8)
        params.update(kw)
        return lgb.LGBMClassifier(**params)
    if name == "xgboost":
        import xgboost as xgb
        return xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.7,
                                 min_child_weight=5, reg_lambda=1.0, tree_method="hist", n_jobs=8, random_state=seed)
    raise ValueError(name)


def cross_val_predict_grouped(model_name: str, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
                              n_splits: int = 5, seed: int = 0, **kw) -> np.ndarray:
    """Out-of-fold probabilities with folds grouped by subject."""
    oof = np.full(len(y), np.nan)
    for tr, te in evaluate.subject_folds(groups, n_splits=n_splits, seed=seed):
        m = make_model(model_name, seed=seed, **kw)
        m.fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    return oof


def summarize(y: np.ndarray, p: np.ndarray, groups: np.ndarray, thr: float = 0.5, n_boot: int = 500) -> dict:
    """Threshold-free and thresholded metrics, AUROC/PR-AUC with subject-bootstrap CIs."""
    from sklearn.metrics import average_precision_score, brier_score_loss
    auc, lo, hi = evaluate.auc_ci(y, p, groups, n_boot=n_boot)
    d = pd.DataFrame({"y": y, "p": p, "g": groups})
    ap, aplo, aphi = evaluate.cluster_bootstrap(d, "g", lambda x: average_precision_score(x.y, x.p), n_boot=n_boot)
    m = evaluate.binary_metrics(y, p, thr)
    return {"AUROC": auc, "AUROC_lo": lo, "AUROC_hi": hi, "PR_AUC": ap, "PR_AUC_lo": aplo, "PR_AUC_hi": aphi,
            "Brier": brier_score_loss(y, p), "sensitivity": m["sensitivity"], "specificity": m["specificity"],
            "PPV": m["ppv"], "F1": m["f1"], "MCC": m["mcc"], "kappa": m["kappa"]}


def per_subject_auc(y: np.ndarray, p: np.ndarray, groups: np.ndarray) -> pd.Series:
    from sklearn.metrics import roc_auc_score
    d = pd.DataFrame({"y": y, "p": p, "g": groups})
    return d.groupby("g").apply(lambda x: roc_auc_score(x.y, x.p) if x.y.nunique() == 2 else np.nan).dropna()
