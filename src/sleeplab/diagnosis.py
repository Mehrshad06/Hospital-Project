"""Night-level diagnosis of sleep disorders with a person-wise 80/20 hold-out (Mehrshad/10).

Two stages, both trained on the training people only:

1. **Signal models (stage 1)** - the validated epoch models (sleep stager, apnea/hypopnea, arousal and
   PLM count models) turn one night of raw signals into automatic night-level indices (AHI and
   sub-indices, arousal index, PLM index, sleep architecture, oximetry). For the *training* nights these
   indices are produced **out-of-fold** (5 folds over the training people), so that stage 2 is trained
   on features with the same error as the test nights get - fitting stage 2 on in-sample indices would
   leak and make it over-trust them.
2. **Diagnosis models (stage 2)** - one classifier per disorder on the night-level indices
   (+ age/sex/BMI), compared with the clinical rule (threshold on the automatic index) and a
   demographics-only baseline. Model choice and decision thresholds come from repeated CV inside the
   training people; the test people are used once.

Patients are referred to by IDs only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config, dataset, evaluate, features, inference, limb, models, oximetry

STAGES = inference.STAGES
SLEEP = ["N1", "N2", "N3", "R"]

# ------------------------------------------------------------------------------------------- targets
BINARY_TARGETS = {
    "osa_moderate_severe": ("Moderate-to-severe OSA (AHI ≥ 15/h)", "ahi_cal", 15.0, ">="),
    "osa_severe": ("Severe OSA (AHI ≥ 30/h)", "ahi_cal", 30.0, ">="),
    "plmd": ("PLMD range (PLM index > 15/h)", "plmi", 15.0, ">"),
    "hypoxemia": ("Sleep-related hypoxemia (T90 ≥ 10 % of sleep)", "t90", 10.0, ">="),
    "low_sleep_efficiency": ("Low sleep efficiency (< 85 %)", "se", 85.0, "<"),
    "positional_osa": ("Positional OSA (supine AHI ≥ 2 × non-supine)", None, None, None),
    "rem_related_osa": ("REM-related OSA (REM AHI ≥ 2 × NREM)", None, None, None),
}
SEVERITY = ("normal", "mild", "moderate", "severe")


def labels(rec: pd.DataFrame) -> pd.DataFrame:
    """Technician-derived diagnosis labels per diagnostic night (NaN = not evaluable)."""
    d = rec.set_index("rec_id")
    ahi = d.calc_AHI
    out = pd.DataFrame(index=d.index)
    out["subject_id"] = d.subject_id
    out["ahi"] = ahi
    out["severity"] = np.digitize(ahi, models.SEVERITY_EDGES)
    out["osa_moderate_severe"] = (ahi >= 15).astype(float)
    out["osa_severe"] = (ahi >= 30).astype(float)
    out["plmd"] = (d.calc_PLMI > 15).astype(float)
    out["hypoxemia"] = (d.calc_T90_pct >= 10).astype(float).where(d.calc_T90_pct.notna())
    out["low_sleep_efficiency"] = (d.calc_SE_pct < 85).astype(float)
    pos_ok = d.calc_AHI_supine.notna() & d.calc_AHI_nonsupine.notna()
    rem_ok = d.calc_AHI_REM.notna() & d.calc_AHI_NREM.notna()
    out["positional_osa"] = ((ahi >= 5) & (d.calc_AHI_supine >= 2 * d.calc_AHI_nonsupine)).astype(float).where(pos_ok)
    out["rem_related_osa"] = ((ahi >= 5) & (d.calc_AHI_REM >= 2 * d.calc_AHI_NREM)).astype(float).where(rem_ok)
    out["age"] = d.age
    out["male"] = (d.sex == "M").astype(float).where(d.sex.isin(["M", "F"]))
    out["bmi"] = d.bmi
    return out


def split_people(lab: pd.DataFrame, test_size: float = 0.2, seed: int = 0) -> tuple[set, set]:
    """Person-wise split, stratified by OSA severity class (each person's most severe night) and PLMD.
    Strata that are too small are merged so every stratum is represented in both parts."""
    p = lab.groupby("subject_id").agg(sev=("severity", "max"), plmd=("plmd", "max"))
    strat = p.sev.astype(int) * 2 + p.plmd.fillna(0).astype(int)
    vc = strat.value_counts()
    strat = strat.where(strat.map(vc) >= 5, p.sev.astype(int) * 2)          # merge rare PLMD strata
    rng = np.random.default_rng(seed)
    test = set()
    for _, members in p.groupby(strat).groups.items():
        m = np.array(sorted(members))
        k = int(round(len(m) * test_size))
        test |= set(rng.choice(m, k, replace=False)) if k else set()
    train = set(p.index) - test
    assert not (train & test)
    return train, test


# ------------------------------------------------------------------------------------------- stage 1
@dataclass
class EpochData:
    """All epoch-level inputs of the reviewed nights, loaded once."""
    E: pd.DataFrame
    scols: list
    apnea_cols: list
    arousal_cols: list
    plm_cols: list
    spo2: dict
    diag_ids: set

    @classmethod
    def load(cls) -> "EpochData":
        rec = dataset.recordings(reviewed_only=True)
        F = pd.read_parquet(config.CACHE_ROOT / "epoch_features.parquet")
        F = F[F.rec_id.isin(rec.rec_id)].reset_index(drop=True)
        yp = pd.read_parquet(config.CACHE_ROOT / "yasa_probs.parquet")
        S = inference.staging_table(F, yp, group="rec_id")
        AF = dataset.cached_table("arousal_features", features.recording_arousal_table, rec.rec_id)
        PT = limb.plm_context(dataset.cached_table(limb.plm_cache_name(), limb.recording_plm_table, rec.rec_id), "rec_id")
        E = S.merge(AF, on=["rec_id", "epoch"], how="left").merge(PT, on=["rec_id", "epoch"], how="left")
        assert len(E) == len(F), "epoch tables do not align"
        E["lm_scored"] = E.lm_scored.fillna(False).astype(bool)
        apnea_cols = models.feature_columns(models.apnea_epochs(F, rec))
        spo2 = {r: features.clean_spo2(dataset.load_signals(r, "slow", mmap=False)[0][0]) for r in rec.rec_id}
        diag = set(rec.loc[rec.study_type == "diagnostic", "rec_id"])
        return cls(E, inference.staging_columns(S), apnea_cols, models.arousal_columns(E), models.plm_columns(E), spo2, diag)


def fit_stage1(data: EpochData, subjects: set) -> dict:
    """Train the four epoch models on the given people only."""
    import lightgbm as lgb
    E = data.E[data.E.subject_id.isin(subjects)]
    St = E[E.stage.isin(STAGES)]
    stager = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8,
                                subsample_freq=1, colsample_bytree=0.6, class_weight="balanced", verbose=-1, n_jobs=8)
    stager.fit(St[data.scols], St.stage.map({s: i for i, s in enumerate(STAGES)}))
    Ap = E[E.rec_id.isin(data.diag_ids) & E.is_sleep & ~E.on_cpap]
    apnea = models.poisson_model().fit(Ap[data.apnea_cols], Ap.n_ah_start)
    Ar = E[E.is_sleep & E.n_arousal_eeg_start.notna()]
    arousal = models.poisson_model().fit(Ar[data.arousal_cols], Ar.n_arousal_eeg_start)
    Pl = E[E.is_sleep & E.lm_scored]
    plm = models.poisson_model().fit(Pl[data.plm_cols], Pl.n_plm_ref)
    return {"stager": stager, "apnea": apnea, "arousal": arousal, "plm": plm}


def predict_nights(data: EpochData, m: dict, rec_ids) -> pd.DataFrame:
    """Automatic night-level indices (no technician input) for the given nights."""
    E = data.E[data.E.rec_id.isin(set(rec_ids))].copy()
    E["auto_stage"] = np.array(STAGES)[m["stager"].predict_proba(E[data.scols]).argmax(1)]
    E["c_ah"] = m["apnea"].predict(E[data.apnea_cols])
    E["c_ar"] = m["arousal"].predict(E[data.arousal_cols])
    E["c_plm"] = m["plm"].predict(E[data.plm_cols])
    rows = []
    for rid, d in E.groupby("rec_id", sort=False):
        sl = d.auto_stage.isin(SLEEP).to_numpy()
        h = sl.sum() / 120
        rate = lambda c, m_: d.loc[m_, c].sum() / (m_.sum() / 120) if m_.sum() / 120 > 0.25 else np.nan  # noqa: E731
        sup, nonsup = features.position_masks(d)
        rem, nrem = sl & (d.auto_stage == "R").to_numpy(), sl & d.auto_stage.isin(["N1", "N2", "N3"]).to_numpy()
        s = data.spo2[rid]
        ssec = oximetry.sleep_seconds(np.where(sl, "N2", "W"), len(s))
        slept = s[: len(ssec)][ssec[: len(s)]]
        rows.append({
            "rec_id": rid, "tst_h": h, "se": 100 * sl.mean(),
            "pct_n1": 100 * (d.auto_stage == "N1").sum() / max(sl.sum(), 1), "pct_n3": 100 * (d.auto_stage == "N3").sum() / max(sl.sum(), 1),
            "pct_r": 100 * (d.auto_stage == "R").sum() / max(sl.sum(), 1),
            "ahi_raw": rate("c_ah", sl), "ahi_rem_raw": rate("c_ah", rem), "ahi_nrem_raw": rate("c_ah", nrem),
            "ahi_supine_raw": rate("c_ah", sl & sup), "ahi_nonsupine_raw": rate("c_ah", sl & nonsup), "supine_pct": 100 * sup[sl].sum() / (sup | nonsup)[sl].sum() if (sup | nonsup)[sl].any() else np.nan,
            "arousal_index": rate("c_ar", sl), "plmi": rate("c_plm", sl),
            "n_good_legs": d.n_good_legs.iloc[0] if "n_good_legs" in d else np.nan,
            "odi3": oximetry.odi(s, ssec, 3), "odi4": oximetry.odi(s, ssec, 4), "t90": oximetry.t90(s, ssec),
            "desat_area": oximetry.desaturation_area(s, ssec),
            "spo2_mean": float(np.nanmean(slept)) if np.isfinite(slept).any() else np.nan,
            "spo2_min": float(np.nanmin(slept)) if np.isfinite(slept).any() else np.nan})
    return pd.DataFrame(rows).set_index("rec_id")


def _calibrate(N: pd.DataFrame, cal: dict) -> pd.DataFrame:
    for c in ["ahi", "ahi_rem", "ahi_nrem", "ahi_supine", "ahi_nonsupine"]:
        N[c + "_cal"] = [float(models.apply_ahi_calibration(v, cal)) if np.isfinite(v) else np.nan for v in N[c + "_raw"]]
    return N


def stage1(data: EpochData, lab: pd.DataFrame, train: set, test: set, n_folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """Night features: out-of-fold for the training people, from the full-training models for the test
    people. The AHI calibration and the conformal residuals are fitted on training nights only (cross-fitted
    for the training nights themselves)."""
    diag = [r for r in lab.index if r in data.diag_ids]
    tr_nights = [r for r in diag if lab.loc[r, "subject_id"] in train]
    te_nights = [r for r in diag if lab.loc[r, "subject_id"] in test]
    subj = np.array(sorted(train))
    fold_of = {s: k for k, s in enumerate(np.random.default_rng(seed).permutation(subj))}
    fold_of = {s: k % n_folds for s, k in fold_of.items()}
    parts = []
    for k in range(n_folds):
        inner_train = {s for s in train if fold_of[s] != k}
        nights_k = [r for r in tr_nights if fold_of[lab.loc[r, "subject_id"]] == k]
        parts.append(predict_nights(data, fit_stage1(data, inner_train), nights_k).assign(fold=k))
    oof = pd.concat(parts)
    test_part = predict_nights(data, fit_stage1(data, train), te_nights).assign(fold=-1)
    # calibration: test nights use all training OOF; training nights are cross-fitted (other folds only)
    ref = lab.ahi
    cal_all = models.fit_ahi_calibration(oof.ahi_raw.to_numpy(), ref.reindex(oof.index).to_numpy())
    res_all = models.ahi_log_residuals(models.apply_ahi_calibration(oof.ahi_raw.to_numpy(), cal_all), ref.reindex(oof.index).to_numpy())
    test_part = _calibrate(test_part, cal_all)
    test_part["res_source"] = "train"
    cal_parts = []
    for k in range(n_folds):
        other = oof[oof.fold != k]
        c = models.fit_ahi_calibration(other.ahi_raw.to_numpy(), ref.reindex(other.index).to_numpy())
        cal_parts.append(_calibrate(oof[oof.fold == k].copy(), c))
    oof = pd.concat(cal_parts)
    N = pd.concat([oof.assign(split="train"), test_part.assign(split="test")])
    N.attrs["ahi_calibration"], N.attrs["ahi_residuals"] = cal_all, [float(v) for v in res_all]
    assert not set(N[N.split == "train"].index) & set(N[N.split == "test"].index)
    return N


# ------------------------------------------------------------------------------------------- stage 2
NIGHT_FEATURES = ["log_ahi", "log_ahi_rem", "log_ahi_nrem", "log_ahi_supine", "log_ahi_nonsupine", "supine_pct",
                  "tst_h", "se", "pct_n1", "pct_n3", "pct_r", "arousal_index", "log_plmi", "n_good_legs",
                  "odi3", "odi4", "t90", "desat_area", "spo2_mean", "spo2_min", "age", "male", "bmi"]
CLINICAL_FEATURES = ["age", "male", "bmi"]


def design(N: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    X = N.copy()
    for c in ["ahi", "ahi_rem", "ahi_nrem", "ahi_supine", "ahi_nonsupine"]:
        X["log_" + c] = np.log1p(X[c + "_cal"])
    X["log_plmi"] = np.log1p(X.plmi)
    return X.join(lab[["age", "male", "bmi"]])


def rule_score(X: pd.DataFrame, target: str) -> tuple[np.ndarray, np.ndarray]:
    """Clinical rule on the automatic indices: (continuous score for AUROC, 0/1 decision)."""
    if target in ("positional_osa", "rem_related_osa"):
        a, b = ("ahi_supine_cal", "ahi_nonsupine_cal") if target == "positional_osa" else ("ahi_rem_cal", "ahi_nrem_cal")
        ratio = ((X[a] + 1) / (X[b] + 1)).fillna(1.0)          # sub-index not measurable -> neutral (no evidence)
        score = np.where(X.ahi_cal >= 5, ratio, 0.0)
        return score, ((X.ahi_cal >= 5) & (X[a] >= 2 * X[b])).fillna(False).astype(int).to_numpy()
    _, col, thr, op = BINARY_TARGETS[target]
    v = X[col].to_numpy(dtype=float)
    if op == "<":
        return -v, (v < thr).astype(int)
    return v, ((v >= thr) if op == ">=" else (v > thr)).astype(int)


def stage2_models(seed: int = 0) -> dict:
    """Candidate diagnosis models (small-sample settings: strong regularisation, shallow trees)."""
    import lightgbm as lgb
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    imp = lambda: SimpleImputer(strategy="median", add_indicator=True)  # noqa: E731
    return {
        "logistic regression": make_pipeline(imp(), StandardScaler(), LogisticRegression(C=0.3, max_iter=5000)),
        "random forest": make_pipeline(imp(), RandomForestClassifier(n_estimators=500, min_samples_leaf=3, max_features="sqrt",
                                                                     random_state=seed, n_jobs=8)),
        "LightGBM": lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=8, subsample=0.8,
                                       subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, random_state=seed, verbose=-1, n_jobs=8),
        "SVM (RBF)": make_pipeline(imp(), StandardScaler(), SVC(C=1.0, probability=True, random_state=seed)),
    }


def clinical_model():
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(C=0.3, max_iter=5000))


def person_folds(groups: np.ndarray, n_splits: int, seed: int):
    return evaluate.random_subject_folds(groups, n_splits, seed)


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])
