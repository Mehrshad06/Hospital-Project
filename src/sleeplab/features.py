"""30-second epoch features and labels from the anonymised dataset.

Design choices (see ``data/README.md`` for the reasoning):

* **Only raw signals are used as model inputs.**  DOMINO's own analysis channels (event lists, FFT
  trends, obstruction curves ...) are derived from the scorer's work or DOMINO's detectors and would
  leak the answer.
* Features describe *amplitude relative to the patient's own recent baseline* (the AASM rules are
  defined as % drop from baseline), so they are largely independent of sensor gain and placement.
* A +-60 s context is summarised because SpO2 falls 10-40 s *after* the respiratory event.
* No per-night z-scoring by default: ``data/04_signals_and_normalization.ipynb`` shows it *lowers*
  AUROC (the share of event epochs ranges from 0 to 98 % between nights, so centring on the night's
  median removes the signal).  ``normalize_per_recording`` is kept for experiments.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, maximum_filter1d, minimum_filter1d, percentile_filter, uniform_filter1d
from scipy.signal import butter, sosfiltfilt, welch

from . import dataset
from .config import EPOCH_S, RESP_FS, SLEEP_STAGES

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 15), "beta": (15, 30)}
AH_TYPES = dataset.AH_TYPES
RESP_FEATURE_CHANNELS = ["FLOW_PRESSURE", "FLOW_THERM", "THORAX", "RIP_THORAX", "RIP_ABDOMEN"]


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _epochs(x: np.ndarray, fs: float, n_ep: int) -> np.ndarray:
    """Reshape a 1-D signal to [n_epochs, samples_per_epoch] (NaN padded)."""
    spe = int(EPOCH_S * fs)
    out = np.full(n_ep * spe, np.nan, dtype=np.float32)
    m = min(len(x), len(out))
    out[:m] = x[:m]
    return out.reshape(n_ep, spe)


def _nanfill(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).copy()
    bad = ~np.isfinite(x)
    if bad.all():
        return np.zeros_like(x)
    if bad.any():
        idx = np.arange(len(x))
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def breathing_amplitude(x: np.ndarray, fs: float, win_s: float = 8.0) -> np.ndarray:
    """Running peak-to-peak amplitude over ~2 breaths (robust percentile range)."""
    w = max(3, int(win_s * fs))
    hi = maximum_filter1d(x, w, mode="nearest")
    lo = minimum_filter1d(x, w, mode="nearest")
    return uniform_filter1d(hi - lo, max(1, int(fs)), mode="nearest")


def baseline(amp: np.ndarray, fs: float, win_s: float = 300.0, q: float = 80) -> np.ndarray:
    """Reference ("normal breathing") amplitude: running ``q``-th percentile over ``win_s`` seconds.

    AASM defines events as a % drop from the pre-event baseline.  In severe OSA events recur every
    30-60 s, so a running *median* would be pulled down by the events themselves; an upper
    percentile over 5 min tracks the amplitude of unobstructed breaths instead.
    """
    step = max(1, int(fs))  # compute on a 1 Hz grid for speed
    a1 = amp[::step]
    k = int(win_s) | 1
    b1 = percentile_filter(a1, q, size=k, mode="nearest")
    return np.repeat(b1, step)[: len(amp)]


# --------------------------------------------------------------------------------------
# feature blocks
# --------------------------------------------------------------------------------------
def respiratory_features(resp: np.ndarray, names: list[str], n_ep: int, fs: float = RESP_FS) -> dict:
    f: dict[str, np.ndarray] = {}
    for ch in RESP_FEATURE_CHANNELS:
        x = resp[names.index(ch)].astype(np.float32)
        if not np.isfinite(x).any() or np.nanstd(x) == 0:
            continue
        x = _nanfill(x)
        sos = butter(2, [0.05, 2.0], btype="band", fs=fs, output="sos")
        xf = sosfiltfilt(sos, x).astype(np.float32)
        amp = breathing_amplitude(xf, fs)
        base = baseline(amp, fs)
        ratio = amp / np.maximum(base, 1e-6)
        R = _epochs(ratio, fs, n_ep)
        A = _epochs(amp, fs, n_ep)
        X = _epochs(xf, fs, n_ep)
        p = ch.lower()
        f[f"{p}_ratio_min"] = np.nanmin(R, axis=1)
        f[f"{p}_ratio_p10"] = np.nanpercentile(R, 10, axis=1)
        f[f"{p}_ratio_med"] = np.nanmedian(R, axis=1)
        f[f"{p}_frac_lt30"] = np.nanmean(R < 0.3, axis=1)  # apnea-like: >70 % amplitude loss
        f[f"{p}_frac_lt70"] = np.nanmean(R < 0.7, axis=1)  # hypopnea-like: >30 % amplitude loss
        f[f"{p}_amp_cv"] = np.nanstd(A, axis=1) / np.maximum(np.nanmean(A, axis=1), 1e-6)
        f[f"{p}_log_std"] = np.log(np.nanstd(X, axis=1) + 1e-6)
        # dominant breathing frequency
        fr, P = welch(np.nan_to_num(X), fs=fs, nperseg=min(X.shape[1], int(20 * fs)), axis=1)
        band = (fr >= 0.08) & (fr <= 0.8)
        f[f"{p}_resp_rate"] = fr[band][np.argmax(P[:, band], axis=1)] * 60
        f[f"{p}_band_power_frac"] = P[:, band].sum(1) / np.maximum(P.sum(1), 1e-12)
    if "RIP_THORAX" in names and "RIP_ABDOMEN" in names:
        a = _epochs(_nanfill(resp[names.index("RIP_THORAX")]), fs, n_ep)
        b = _epochs(_nanfill(resp[names.index("RIP_ABDOMEN")]), fs, n_ep)
        a = a - a.mean(1, keepdims=True)
        b = b - b.mean(1, keepdims=True)
        den = np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
        f["rip_thorax_abdomen_corr"] = np.where(den > 0, (a * b).sum(1) / np.maximum(den, 1e-12), np.nan)
    if "SNORE_ENV" in names:
        s = resp[names.index("SNORE_ENV")]
        if np.isfinite(s).any():
            S = _epochs(np.log1p(np.maximum(_nanfill(s), 0)), fs, n_ep)
            f["snore_mean"] = np.nanmean(S, 1)
            f["snore_p90"] = np.nanpercentile(S, 90, 1)
    return f


def clean_spo2(spo2: np.ndarray, max_step: float = 4.0, pad_s: int = 5) -> np.ndarray:
    """Remove oximeter artefacts: values outside 60-100 %, jumps > ``max_step`` %/s, +-``pad_s`` s around them.

    DOMINO's SpO2 trend already blanks artefacts while the raw EDF channel does not; applying this same
    filter to both makes the desaturation features agree (r 0.97-0.99 on the exported nights, see
    Mehrshad/05) - without it the two sources disagree (r 0.24-0.45).
    """
    s = np.asarray(spo2, dtype=np.float64).copy()
    s[(s < 60) | (s > 100)] = np.nan
    jump = np.abs(np.diff(np.r_[s[0], s])) > max_step
    bad = binary_dilation(~np.isfinite(s) | jump, iterations=pad_s)
    s[bad] = np.nan
    return s.astype(np.float32)


def spo2_hr_position_features(slow: np.ndarray, n_ep: int) -> dict:
    f: dict[str, np.ndarray] = {}
    spo2, hr, pos = clean_spo2(slow[0]), slow[1], slow[2]
    S = _epochs(spo2, 1, n_ep)
    f["spo2_mean"] = np.nanmean(S, 1)
    f["spo2_min"] = np.nanmin(np.where(np.isfinite(S), S, np.inf), 1)
    f["spo2_min"][~np.isfinite(f["spo2_min"])] = np.nan
    f["spo2_valid_frac"] = np.isfinite(S).mean(1)
    # desaturation relative to the preceding 2-min maximum, looking 45 s ahead (SpO2 lags the event)
    s = _nanfill(spo2)
    prev_max = maximum_filter1d(s, 120, origin=59, mode="nearest")
    ahead_min = minimum_filter1d(s, 45, origin=-22, mode="nearest")
    drop = prev_max - ahead_min
    D = _epochs(drop, 1, n_ep)
    f["spo2_drop_max"] = np.nanmax(D, 1)
    f["spo2_drop_mean"] = np.nanmean(D, 1)
    f["spo2_below90_frac"] = np.nanmean(S < 90, 1)
    f["spo2_slope"] = np.nanmean(np.diff(S, axis=1), 1)
    H = _epochs(hr, 1, n_ep)
    f["hr_mean"] = np.nanmean(H, 1)
    f["hr_std"] = np.nanstd(H, 1)
    f["hr_range"] = np.nanmax(H, 1) - np.nanmin(H, 1)
    P = _epochs(pos, 1, n_ep)
    p = np.nanmedian(P, 1)
    f["pos_supine"] = (p == 0).astype(float)
    f["pos_lateral"] = np.isin(p, [1, 2]).astype(float)
    f["pos_prone_upright"] = np.isin(p, [3, 4]).astype(float)
    return f


def position_masks(feat: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Supine/non-supine masks; all-zero or absent position indicators mean unknown.

    Works with existing feature caches without changing the trained feature schema.
    """
    cols = ["pos_supine", "pos_lateral", "pos_prone_upright"]
    p = feat.reindex(columns=cols).fillna(0).to_numpy()
    valid = (p >= 0.5).sum(axis=1) == 1
    return valid & (p[:, 0] >= 0.5), valid & (p[:, 1:] >= 0.5).any(axis=1)


def exg_features(exg: np.ndarray, names: list[str], n_ep: int, fs: float) -> dict:
    f: dict[str, np.ndarray] = {}
    for ch in ["C4-M1", "F4-M1", "O2-M1"]:
        i = names.index(ch)
        x = exg[i].astype(np.float32)
        if not np.isfinite(x).any():
            alt = ch.replace("4", "3").replace("M1", "M2").replace("O2", "O1")
            x = exg[names.index(alt)].astype(np.float32)
        if not np.isfinite(x).any():
            continue
        X = np.nan_to_num(_epochs(x, fs, n_ep))
        fr, P = welch(X, fs=fs, nperseg=int(4 * fs), axis=1)
        tot = P[:, (fr >= 0.5) & (fr <= 30)].sum(1) + 1e-12
        p = ch.split("-")[0].lower()
        f[f"eeg_{p}_log_power"] = np.log(tot)
        for b, (lo, hi) in BANDS.items():
            f[f"eeg_{p}_{b}_rel"] = P[:, (fr >= lo) & (fr < hi)].sum(1) / tot
        f[f"eeg_{p}_delta_beta"] = np.log((f[f"eeg_{p}_delta_rel"] + 1e-6) / (f[f"eeg_{p}_beta_rel"] + 1e-6))
        cum = np.cumsum(P[:, (fr >= 0.5) & (fr <= 30)], 1) / tot[:, None]
        f[f"eeg_{p}_sef95"] = fr[(fr >= 0.5) & (fr <= 30)][np.argmax(cum >= 0.95, axis=1)]
        d1 = np.diff(X, axis=1)
        d2 = np.diff(d1, axis=1)
        v0, v1, v2 = X.var(1) + 1e-12, d1.var(1) + 1e-12, d2.var(1) + 1e-12
        f[f"eeg_{p}_hjorth_mob"] = np.sqrt(v1 / v0)
        f[f"eeg_{p}_hjorth_comp"] = np.sqrt(v2 / v1) / np.sqrt(v1 / v0)
    for ch, key in [("E1-M2", "eog_l"), ("E2-M1", "eog_r"), ("CHIN", "emg_chin"), ("LEG_L", "emg_leg_l"),
                    ("LEG_R", "emg_leg_r")]:
        x = exg[names.index(ch)].astype(np.float32)
        if not np.isfinite(x).any():
            continue
        X = np.nan_to_num(_epochs(x, fs, n_ep))
        f[f"{key}_log_rms"] = np.log(np.sqrt((X ** 2).mean(1)) + 1e-6)
        if key == "emg_chin":  # burstiness (phasic activity, arousals)
            r = np.sqrt(uniform_filter1d(X ** 2, int(fs), axis=1))
            f[f"{key}_burst"] = np.log((np.percentile(r, 95, 1) + 1e-6) / (np.median(r, 1) + 1e-6))
    if "E1-M2" in names and "E2-M1" in names:
        a = np.nan_to_num(_epochs(exg[names.index("E1-M2")].astype(np.float32), fs, n_ep))
        b = np.nan_to_num(_epochs(exg[names.index("E2-M1")].astype(np.float32), fs, n_ep))
        den = np.sqrt(((a - a.mean(1, keepdims=True)) ** 2).sum(1) * ((b - b.mean(1, keepdims=True)) ** 2).sum(1))
        f["eog_lr_corr"] = np.where(den > 0, ((a - a.mean(1, keepdims=True)) * (b - b.mean(1, keepdims=True))).sum(1)
                                    / np.maximum(den, 1e-12), np.nan)
    return f


def add_context(df: pd.DataFrame, cols: list[str], lags=(-2, -1, 1, 2)) -> pd.DataFrame:
    """Neighbour-epoch copies of selected features (within one recording)."""
    extra = {}
    for c in cols:
        for k in lags:
            extra[f"{c}_{'lead' if k > 0 else 'lag'}{abs(k)}"] = df[c].shift(-k)
    return pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)


# --------------------------------------------------------------------------------------
# labels
# --------------------------------------------------------------------------------------
def epoch_labels(events: pd.DataFrame, n_ep: int) -> pd.DataFrame:
    """Seconds of overlap between each epoch and each event family/type."""
    lab = {k: np.zeros(n_ep, np.float32) for k in
           ["ov_obstructive", "ov_central", "ov_mixed", "ov_hypopnea", "ov_rera", "ov_desat", "ov_arousal", "ov_limb"]}
    typemap = {"Obstructive Apnea": "ov_obstructive", "Central Apnea": "ov_central", "Mixed Apnea": "ov_mixed",
               "Hypopnea": "ov_hypopnea", "RERA": "ov_rera"}
    starts = np.arange(n_ep) * EPOCH_S
    for _, e in events.iterrows():
        key = typemap.get(e["type"]) or {"desaturation": "ov_desat", "arousal": "ov_arousal",
                                         "limb": "ov_limb"}.get(e["family"])
        if key is None or not np.isfinite(e["onset_s"]):
            continue
        s, t = e["onset_s"], e["onset_s"] + max(e["duration_s"], 0.5)
        i0, i1 = int(max(s // EPOCH_S, 0)), int(min(t // EPOCH_S, n_ep - 1))
        for i in range(i0, i1 + 1):
            lab[key][i] += max(0.0, min(t, starts[i] + EPOCH_S) - max(s, starts[i]))
    out = pd.DataFrame(lab)
    # events counted in the epoch where they start (AASM) - used for AHI estimation
    ah = events[events["type"].isin(AH_TYPES)]
    cnt = np.zeros(n_ep, np.int16)
    ep = (ah["onset_s"] // EPOCH_S).astype(int)
    ep = ep[(ep >= 0) & (ep < n_ep)]
    np.add.at(cnt, ep.to_numpy(), 1)
    out["n_ah_start"] = cnt
    return out


# --------------------------------------------------------------------------------------
# one recording
# --------------------------------------------------------------------------------------
CONTEXT_COLS = ["spo2_drop_max", "flow_pressure_ratio_min", "flow_therm_ratio_min", "thorax_ratio_min",
                "rip_abdomen_ratio_min", "flow_pressure_frac_lt70", "hr_range", "eeg_c4_log_power", "emg_chin_log_rms"]


def features_from_arrays(resp: np.ndarray, rnames: list[str], rfs: float, slow: np.ndarray,
                         exg: np.ndarray, enames: list[str], efs: float, n_ep: int) -> pd.DataFrame:
    """Feature table for one night from signal arrays (shared by training and ``inference``)."""
    feats = {}
    feats.update(respiratory_features(resp, rnames, n_ep, rfs))
    feats.update(spo2_hr_position_features(slow, n_ep))
    feats.update(exg_features(exg, enames, n_ep, efs))
    df = pd.DataFrame(feats)
    return add_context(df, [c for c in CONTEXT_COLS if c in df])


def recording_features(rec_id: str) -> pd.DataFrame:
    meta = dataset.load_meta(rec_id)
    hyp = dataset.load_hypnogram(rec_id)
    ev = dataset.load_events(rec_id)
    grid = dataset.epoch_grid(hyp, meta["duration_s"])
    n_ep = len(grid)
    resp, rfs, rnames = dataset.load_signals(rec_id, "resp", mmap=False)
    slow, _, _ = dataset.load_signals(rec_id, "slow", mmap=False)
    exg, efs, enames = dataset.load_signals(rec_id, "exg", mmap=False)
    df = features_from_arrays(resp, rnames, rfs, slow, exg, enames, efs, n_ep)
    df.insert(0, "rec_id", rec_id)
    df.insert(1, "subject_id", meta["subject_id"])
    df.insert(2, "cohort", meta["cohort"])
    df.insert(3, "epoch", grid["epoch"].to_numpy())
    df.insert(4, "stage", grid["stage"].to_numpy())
    df.insert(5, "stage_auto", hyp.set_index("epoch")["stage_auto"].reindex(grid["epoch"]).to_numpy()
              if "stage_auto" in hyp else None)
    cp = meta.get("cpap_onset_s")
    df.insert(6, "on_cpap", (grid["onset_s"].to_numpy() >= cp) if cp is not None else False)
    df.insert(7, "time_h", grid["onset_s"].to_numpy() / 3600)
    labels = epoch_labels(ev, n_ep)
    df = pd.concat([df.reset_index(drop=True), labels], axis=1)
    df["is_sleep"] = df["stage"].isin(SLEEP_STAGES)
    ov_ah = df[["ov_obstructive", "ov_central", "ov_mixed", "ov_hypopnea"]].sum(1)
    df["y_ah"] = (ov_ah >= 5).astype(np.int8)  # >= 5 s of apnea/hypopnea inside the epoch
    df["y_apnea"] = (df[["ov_obstructive", "ov_central", "ov_mixed"]].sum(1) >= 5).astype(np.int8)
    df["y_type"] = np.select(
        [df["y_ah"] == 0, df[["ov_obstructive", "ov_mixed"]].sum(1) >= df[["ov_central", "ov_hypopnea"]].max(1),
         df["ov_central"] >= df["ov_hypopnea"]], ["none", "obstructive", "central"], "hypopnea")
    for c in df.select_dtypes(include="float64").columns:
        df[c] = df[c].astype(np.float32)
    return df


def normalize_per_recording(df: pd.DataFrame, cols: list[str], group: str = "rec_id") -> pd.DataFrame:
    """Robust z-score of each feature within each recording (median / IQR).

    Removes between-patient offsets, but in this dataset it *reduces* apnea-detection performance
    (see data/04): use only for experiments or for signals without a physiological baseline.
    """
    out = df.copy()
    g = df.groupby(group)[cols]
    med = g.transform("median")
    iqr = g.transform(lambda s: s.quantile(0.75) - s.quantile(0.25))
    out[cols] = (df[cols] - med) / iqr.where(iqr > 1e-9, 1.0)
    return out


# --------------------------------------------------------------------------------------
# arousal-specific (sub-epoch) features - used by Mehrshad/06; not part of the standard table
# --------------------------------------------------------------------------------------
def _rolling_baseline(x: np.ndarray, win: int) -> np.ndarray:
    """Median of the preceding ``win`` samples (1 Hz series), excluding the current second."""
    from scipy.ndimage import median_filter as _mf
    k = win | 1
    med = _mf(x, size=k, mode="nearest", origin=k // 2)  # window ends at the current sample
    return np.r_[med[:1], med[:-1]]


def arousal_features(exg: np.ndarray, names: list[str], fs: float, slow: np.ndarray, n_ep: int) -> pd.DataFrame:
    """Per-epoch summaries of *abrupt* changes (AASM arousal: shift to alpha/theta/>16 Hz for >= 3 s
    after >= 10 s of stable sleep; in REM also a chin-EMG increase).

    A 1-Hz spectrogram (2-s windows) of the central EEG gives the fast-power fraction (alpha + beta) and
    the log total power; each is compared with the median of the preceding 30 s and smoothed over 3 s.
    Chin EMG (1-s RMS) and heart rate are compared with their preceding 60 s.
    """
    from scipy.signal import stft
    n_s = n_ep * EPOCH_S
    out: dict[str, np.ndarray] = {}
    ch = "C4-M1" if np.isfinite(exg[names.index("C4-M1")]).any() else "C3-M2"
    x = np.nan_to_num(exg[names.index(ch)].astype(np.float64))
    f, t, Z = stft(x, fs=fs, nperseg=int(2 * fs), noverlap=int(fs), boundary=None, padded=False)
    P = np.abs(Z) ** 2
    tot = P[(f >= 0.5) & (f < 30)].sum(0) + 1e-12
    fast = P[(f >= 8) & (f < 30)].sum(0) / tot
    theta = P[(f >= 4) & (f < 8)].sum(0) / tot
    sec = np.arange(n_s)
    series = {"fast": np.interp(sec, t, fast), "theta": np.interp(sec, t, theta), "logpow": np.interp(sec, t, np.log(tot))}
    emg = exg[names.index("CHIN")].astype(np.float64)
    if np.isfinite(emg).any():
        e = np.nan_to_num(emg)[: int(n_s * fs)]
        e = np.pad(e, (0, max(0, int(n_s * fs) - len(e))))
        series["emg"] = np.log(np.sqrt((e.reshape(n_s, int(fs)) ** 2).mean(1)) + 1e-6)
    hr = np.asarray(slow[1][:n_s], dtype=np.float64)
    if np.isfinite(hr).any():
        series["hr"] = _nanfill(np.pad(hr, (0, max(0, n_s - len(hr))), constant_values=np.nan))
    for key, s in series.items():
        base = _rolling_baseline(s, 60 if key in ("emg", "hr") else 30)
        jump = uniform_filter1d(s - base, 3, mode="nearest")  # sustained >= ~3 s
        J = jump.reshape(n_ep, EPOCH_S)
        out[f"ar_{key}_jump_max"] = J.max(1)
        out[f"ar_{key}_jump_p90"] = np.percentile(J, 90, axis=1)
        thr = np.nanpercentile(jump, 90)  # night-specific "large jump" level
        out[f"ar_{key}_jump_secs"] = (J > thr).sum(1).astype(np.float32)
    df = pd.DataFrame(out)
    return add_context(df, [c for c in df.columns if c.endswith("_jump_max")], lags=(-1, 1))


def recording_arousal_table(rec_id: str) -> pd.DataFrame:
    """Arousal features of one night of the anonymised dataset plus the EEG-arousal labels.

    ``ov_arousal_eeg`` = seconds of the epoch covered by an EEG-scored arousal, ``n_arousal_eeg_start`` =
    EEG arousals starting in the epoch (the target of the arousal count model, Mehrshad/06).
    Autonomic and EMG-only arousals are separate DOMINO annotations and are not used.
    """
    meta = dataset.load_meta(rec_id)
    n = len(dataset.epoch_grid(dataset.load_hypnogram(rec_id), meta["duration_s"]))
    exg, fs, names = dataset.load_signals(rec_id, "exg", mmap=False)
    slow, _, _ = dataset.load_signals(rec_id, "slow", mmap=False)
    af = arousal_features(exg, names, fs, slow, n)
    ev = dataset.load_events(rec_id)
    ar = ev[(ev.family == "arousal") & ev.type.str.contains(r"\(EEG\)")]
    ov, cnt = np.zeros(n), np.zeros(n)
    for s, d in zip(ar.onset_s.to_numpy(), ar.duration_s.to_numpy()):
        e = s + max(d, 0.5)
        for i in range(int(max(s // EPOCH_S, 0)), int(min(e // EPOCH_S, n - 1)) + 1):
            ov[i] += max(0.0, min(e, (i + 1) * EPOCH_S) - max(s, i * EPOCH_S))
        if 0 <= int(s // EPOCH_S) < n:
            cnt[int(s // EPOCH_S)] += 1
    af.insert(0, "rec_id", rec_id)
    af.insert(1, "epoch", np.arange(n))
    af["ov_arousal_eeg"] = ov
    af["n_arousal_eeg_start"] = cnt
    return af
