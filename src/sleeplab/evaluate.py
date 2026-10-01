"""Evaluation and statistics helpers.

Everything is **subject-aware**: epochs from one night (and nights from one person) are strongly
correlated, so confidence intervals resample *subjects*, and cross-validation never puts the same
subject in training and test data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (average_precision_score, cohen_kappa_score, f1_score, matthews_corrcoef,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut


# --------------------------------------------------------------------------------------
# cross-validation
# --------------------------------------------------------------------------------------
def subject_folds(groups: np.ndarray, n_splits: int | None = 5, seed: int = 0):
    """Subject-grouped folds (``n_splits=None`` -> leave-one-subject-out)."""
    if n_splits is None:
        return list(LeaveOneGroupOut().split(np.zeros(len(groups)), groups=groups))
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(groups)))
    perm = {g: i for i, g in enumerate(rng.permutation(uniq))}
    remapped = np.array([perm[g] for g in groups])
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), groups=remapped))


def random_subject_folds(groups: np.ndarray, n_splits: int = 5, seed: int = 0):
    """Subject-grouped folds with a fully random assignment of people to folds (equal numbers of people).

    ``subject_folds`` balances the number of *epochs* per fold, so different seeds give almost the same
    folds; this function is used for repeated cross-validation (different seeds -> different splits).
    """
    rng = np.random.default_rng(seed)
    uniq = rng.permutation(np.array(sorted(set(groups))))
    fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
    f = np.array([fold_of[g] for g in groups])
    idx = np.arange(len(groups))
    return [(idx[f != k], idx[f == k]) for k in range(n_splits)]


# --------------------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------------------
def binary_metrics(y: np.ndarray, p: np.ndarray, thr: float = 0.5) -> dict:
    yhat = (p >= thr).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    return {
        "roc_auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
        "pr_auc": average_precision_score(y, p) if len(set(y)) > 1 else np.nan,
        "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
        "ppv": tp / max(tp + fp, 1), "f1": f1_score(y, yhat, zero_division=0),
        "mcc": matthews_corrcoef(y, yhat) if len(set(yhat)) > 1 else 0.0,
        "kappa": cohen_kappa_score(y, yhat) if len(set(yhat)) > 1 else 0.0,
        "accuracy": (tp + tn) / max(len(y), 1), "prevalence": float(np.mean(y)),
    }


def cluster_bootstrap(df: pd.DataFrame, group: str, fn, n_boot: int = 1000, seed: int = 0,
                      alpha: float = 0.05) -> tuple[float, float, float]:
    """Point estimate and percentile CI of ``fn(df)`` resampling whole subjects with replacement."""
    rng = np.random.default_rng(seed)
    groups = df[group].unique()
    idx = {g: np.where(df[group].to_numpy() == g)[0] for g in groups}
    est = fn(df)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(groups, size=len(groups), replace=True)
        rows = np.concatenate([idx[g] for g in pick])
        try:
            vals.append(fn(df.iloc[rows]))
        except ValueError:
            continue
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(est), float(lo), float(hi)


def auc_ci(y, p, groups, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    d = pd.DataFrame({"y": y, "p": p, "g": groups})
    return cluster_bootstrap(d, "g", lambda x: roc_auc_score(x["y"], x["p"]), n_boot, seed)


# --------------------------------------------------------------------------------------
# agreement statistics (predicted vs scored AHI, auto vs manual scoring)
# --------------------------------------------------------------------------------------
def icc_2_1(a: np.ndarray, b: np.ndarray) -> float:
    """ICC(2,1): two-way random effects, absolute agreement, single measurement (Koo & Li 2016)."""
    x = np.column_stack([a, b]).astype(float)
    x = x[np.isfinite(x).all(1)]
    n, k = x.shape
    gm = x.mean()
    msr = k * ((x.mean(1) - gm) ** 2).sum() / (n - 1)
    msc = n * ((x.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((x - x.mean(1, keepdims=True) - x.mean(0, keepdims=True) + gm) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def bland_altman(ref: np.ndarray, test: np.ndarray) -> dict:
    d = np.asarray(test, float) - np.asarray(ref, float)
    ok = np.isfinite(d)
    bias, sd = d[ok].mean(), d[ok].std(ddof=1)
    return {"bias": bias, "sd": sd, "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd}


def severity_class(ahi: np.ndarray) -> np.ndarray:
    return np.digitize(np.asarray(ahi, float), [5, 15, 30])  # 0 normal, 1 mild, 2 moderate, 3 severe


def ahi_agreement(ref: np.ndarray, est: np.ndarray) -> dict:
    """Agreement statistics between a reference AHI and an estimate (undefined pairs are skipped)."""
    ref, est = np.asarray(ref, float), np.asarray(est, float)
    ok = np.isfinite(ref) & np.isfinite(est)
    n_skipped = int((~ok).sum())
    ref, est = ref[ok], est[ok]
    ba = bland_altman(ref, est)
    sr, se = severity_class(ref), severity_class(est)
    return {
        "n": int(len(ref)), "n_skipped": n_skipped, "pearson_r": stats.pearsonr(ref, est)[0],
        "spearman_rho": stats.spearmanr(ref, est)[0], "icc_2_1": icc_2_1(ref, est),
        "mae": float(np.mean(np.abs(est - ref))), "bias": ba["bias"],
        "loa_low": ba["loa_low"], "loa_high": ba["loa_high"],
        "severity_accuracy": float(np.mean(sr == se)),
        "severity_kappa_linear": cohen_kappa_score(sr, se, weights="linear"),
        "osa_ge15_accuracy": float(np.mean((ref >= 15) == (est >= 15))),
    }


# --------------------------------------------------------------------------------------
# effect sizes / study design
# --------------------------------------------------------------------------------------
def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """P(X > Y) - P(X < Y); robust effect size for two groups (|d| > 0.47 = large)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return float(2 * u / (len(x) * len(y)) - 1)


def icc_1(values: np.ndarray, groups: np.ndarray) -> float:
    """ICC(1): share of variance between groups (e.g. how much of a feature's variance is between subjects)."""
    df = pd.DataFrame({"v": values, "g": groups}).dropna()
    k = df.groupby("g").size()
    n0 = (len(df) - (k ** 2).sum() / len(df)) / (len(k) - 1)
    gm = df.v.mean()
    msb = (k * (df.groupby("g").v.mean() - gm) ** 2).sum() / (len(k) - 1)
    msw = ((df.v - df.groupby("g").v.transform("mean")) ** 2).sum() / (len(df) - len(k))
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def design_effect(icc: float, m: float) -> float:
    """Variance inflation of clustered data: 1 + (m - 1) * ICC (m = mean cluster size)."""
    return 1 + (m - 1) * icc


def lag1_autocorr(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3 or x.std() == 0:
        return np.nan
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])
