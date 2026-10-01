"""Canonical channel definitions and signal conditioning shared by both data sources.

Two EDF montages occur in the exported nights:

* **Montage B** (20 nights, diagnostic set-up): ``F4:M1 ... O1:M2`` at 256 Hz, ``E1:M2``/``E2:M1``,
  ``EMG`` (chin, bipolar), ``PLM l/r``, ``ECG II``, nasal ``Pressure Flow``, thermistor ``Flow Th.``,
  effort ``Thorax``, ``RIP Thorax``/``RIP Abdomen``, ``Pressure Snore``, ``SPO2``, ``Pulse``, ``Pos.``
* **Montage A** (5 nights, CPAP-titration set-up): ``F4:A1 ... O1:A2`` at 128 Hz, ``EOG1:A2``/``EOG2:A1``,
  ``PLMl/PLMr``, ``ECG 2``, plus CPAP device channels (``Flow DVH``, ``Pressure D``, ``Leak DVH``) and no
  thermistor.

The DOMINO database (``.fes`` files) stores referential channels; derivations are rebuilt with the
AASM-recommended references (contralateral mastoid).
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt

from .config import ECG_FS, EXG_FS, RESP_FS

# canonical name -> candidate EDF labels (first match wins)
EDF_ALIASES: dict[str, list[str]] = {
    "F4-M1": ["F4:M1", "F4:A1"],
    "C4-M1": ["C4:M1", "C4:A1"],
    "O2-M1": ["O2:M1", "O2:A1"],
    "F3-M2": ["F3:M2", "F3:A2"],
    "C3-M2": ["C3:M2", "C3:A2"],
    "O1-M2": ["O1:M2", "O1:A2"],
    "E1-M2": ["E1:M2", "EOG1:A2"],
    "E2-M1": ["E2:M1", "EOG2:A1"],
    "CHIN": ["EMG"],  # fallback only - see EDF_DIFF
    "LEG_L": ["PLM l", "PLMl"],
    "LEG_R": ["PLM r", "PLMr"],
    "ECG": ["ECG II", "ECG 2"],
    "FLOW_PRESSURE": ["Pressure Flow"],
    "FLOW_THERM": ["Flow Th."],
    "THORAX": ["Thorax"],
    "RIP_THORAX": ["RIP Thorax"],
    "RIP_ABDOMEN": ["RIP Abdomen"],
    "SNORE": ["Pressure Snore"],
}


# Channels rebuilt as bipolar differences of filtered referential channels (10-100 Hz), exactly as the
# DOMINO database stores them.  The EDF "EMG" channel is unfiltered and is used only as a fallback.
EDF_DIFF: dict[str, list[tuple[str, str]]] = {"CHIN": [("EMG1", "EMG2"), ("EMG+", "EMG-")]}


def resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Polyphase resampling with anti-aliasing (identity if rates match)."""
    if abs(fs_in - fs_out) < 1e-9:
        return x.astype(np.float32, copy=False)
    fr = Fraction(int(round(fs_out)), int(round(fs_in))).limit_denominator(1000)
    return resample_poly(x.astype(np.float64), fr.numerator, fr.denominator).astype(np.float32)


def envelope(x: np.ndarray, fs_in: float, fs_out: float, win_s: float = 0.25) -> np.ndarray:
    """RMS envelope (for snore / high-frequency channels) sampled at ``fs_out``."""
    w = max(1, int(round(win_s * fs_in)))
    p = np.convolve(x.astype(np.float64) ** 2, np.ones(w) / w, mode="same")
    step = int(round(fs_in / fs_out))
    return np.sqrt(np.maximum(p[::step], 0)).astype(np.float32)


def fit_length(x: np.ndarray, n: int) -> np.ndarray:
    """Crop or edge-pad a 1-D signal to exactly ``n`` samples."""
    if len(x) >= n:
        return x[:n]
    pad = np.full(n - len(x), x[-1] if len(x) else np.nan, dtype=x.dtype)
    return np.concatenate([x, pad])


def shift_start(x: np.ndarray, fs: float, offset_s: float) -> np.ndarray:
    """Signal whose first sample is ``offset_s`` after t0 -> signal starting at t0 (edge padded)."""
    k = int(round(offset_s * fs))
    if k <= 0:
        return x[-k:] if k < 0 else x
    return np.concatenate([np.full(k, x[0] if len(x) else np.nan, dtype=x.dtype), x])


TARGET_FS = {**{c: EXG_FS for c in ["F4-M1", "C4-M1", "O2-M1", "F3-M2", "C3-M2", "O1-M2", "E1-M2", "E2-M1",
                                     "CHIN", "LEG_L", "LEG_R"]},
             "ECG": ECG_FS,
             **{c: RESP_FS for c in ["FLOW_PRESSURE", "FLOW_THERM", "THORAX", "RIP_THORAX", "RIP_ABDOMEN"]}}


def heart_rate_from_ecg(ecg: np.ndarray, fs: float, n_seconds: int | None = None) -> np.ndarray:
    """Instantaneous heart rate (bpm) on a 1 Hz grid from a single ECG lead.

    Band-pass 5-20 Hz, squared-derivative energy, R-peak picking (refractory 0.33 s), physiological
    RR limits (30-200 bpm), 5-beat median filter, linear interpolation.  Used for *all* nights (training
    and new EDF files) so that heart-rate features never depend on DOMINO's own heart-rate analysis.
    """
    x = np.asarray(ecg, dtype=np.float64)
    n = int(len(x) / fs) if n_seconds is None else n_seconds
    out = np.full(n, np.nan, dtype=np.float32)
    ok = np.isfinite(x)
    if ok.mean() < 0.5 or np.nanstd(x) == 0:
        return out
    x = np.where(ok, x, 0.0)
    x = sosfiltfilt(butter(3, [5, 20], btype="band", fs=fs, output="sos"), x)
    e = np.gradient(x) ** 2
    w = max(1, int(0.1 * fs))
    e = np.convolve(e, np.ones(w) / w, mode="same")
    pk, _ = find_peaks(e, height=0.3 * np.percentile(e, 98), distance=int(0.33 * fs))
    if len(pk) < 10:
        return out
    t = pk[1:] / fs
    hr = 60.0 / (np.diff(pk) / fs)
    good = (hr > 30) & (hr < 200)
    t, hr = t[good], median_filter(hr[good], 5)
    if len(t) < 10:
        return out
    out[:] = np.interp(np.arange(n), t, hr).astype(np.float32)
    gaps = np.diff(np.r_[0, t, n])  # no interpolation across > 10 s without detected beats
    idx = np.searchsorted(t, np.arange(n))
    prev_t = np.where(idx > 0, t[np.clip(idx - 1, 0, len(t) - 1)], -1e9)
    next_t = np.where(idx < len(t), t[np.clip(idx, 0, len(t) - 1)], 1e9)
    out[(next_t - prev_t) > 10] = np.nan
    return out
