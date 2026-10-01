"""Oximetry biomarkers beyond the AHI (Levy et al. 2021, npj Digit Med; Azarbarzin et al. 2019, Eur Heart J;
Malhotra et al. 2021, Sleep - see ``book/``).

All functions work on a 1-Hz SpO2 series that has been cleaned with ``features.clean_spo2`` and on a 1-Hz
sleep mask (True = the second belongs to a sleep epoch).

* **ODI** (oxygen desaturation index): desaturations of >= 3 % (or 4 %) below the maximum of the preceding
  2 min, lasting >= 10 s, starting in sleep, per hour of sleep.
* **T90**: share of sleep time with SpO2 < 90 %.
* **Desaturation area** (Levy: DA): area of every desaturation below its own baseline, summed per hour of
  sleep (%·min/h) - computable from the oximeter alone.
* **Hypoxic burden** (Azarbarzin 2019): the SpO2 curves of all respiratory events are averaged around the
  event *end*; the averaged curve defines a search window (from its last peak before the nadir to its first
  peak after it). For each event, the area below the event's own baseline (maximum SpO2 in the 100 s before
  the event end) inside that window is summed (overlaps counted once) and divided by sleep time (%·min/h).
  It needs respiratory-event end times (here: the technician's events, as reference).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d, uniform_filter1d


def _fill(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    ok = np.isfinite(s)
    if not ok.any():
        return s
    idx = np.arange(len(s))
    return np.interp(idx, idx[ok], s[ok])


def desaturations(spo2: np.ndarray, drop: float = 3.0, min_s: int = 10, ref_s: int = 120) -> pd.DataFrame:
    """Desaturation episodes: SpO2 at least ``drop`` % below the maximum of the preceding ``ref_s`` seconds
    for at least ``min_s`` seconds. Columns: start_s, end_s, baseline, nadir, area (%·s below baseline)."""
    s = np.asarray(spo2, dtype=np.float64)
    valid = np.isfinite(s)
    f = _fill(s)
    ref = maximum_filter1d(f, ref_s, origin=(ref_s - 1) // 2, mode="nearest")  # max of the preceding window
    below = ((ref - f) >= drop) & valid
    edges = np.flatnonzero(np.diff(np.r_[0, below.astype(np.int8), 0]))
    rows = []
    for a, b in zip(edges[0::2], edges[1::2]):
        if b - a < min_s:
            continue
        base = ref[a]
        seg = f[a:b]
        rows.append((a, b, base, float(seg.min()), float(np.clip(base - seg, 0, None).sum())))
    return pd.DataFrame(rows, columns=["start_s", "end_s", "baseline", "nadir", "area"])


def odi(spo2: np.ndarray, sleep_s: np.ndarray, drop: float = 3.0) -> float:
    """Desaturations (detected at 3 %) whose depth (baseline - nadir) is >= ``drop`` %, starting in sleep, per
    hour of sleep. Detecting at 3 % and grading by depth keeps ODI4 <= ODI3."""
    d = desaturations(spo2, 3.0)
    d = d[(d.baseline - d.nadir) >= drop]
    tst_h = sleep_s.sum() / 3600
    if tst_h <= 0:
        return np.nan
    st = d.start_s.to_numpy(dtype=int)
    return float(sleep_s[np.clip(st, 0, len(sleep_s) - 1)].sum() / tst_h) if len(st) else 0.0


def t90(spo2: np.ndarray, sleep_s: np.ndarray) -> float:
    s = np.asarray(spo2, dtype=np.float64)[: len(sleep_s)]
    m = sleep_s[: len(s)] & np.isfinite(s)
    return float(100 * (s[m] < 90).mean()) if m.any() else np.nan


def desaturation_area(spo2: np.ndarray, sleep_s: np.ndarray, drop: float = 3.0) -> float:
    """Sum of desaturation areas (3 % desaturations starting in sleep) per hour of sleep, in %·min/h."""
    d = desaturations(spo2, drop)
    tst_h = sleep_s.sum() / 3600
    if tst_h <= 0:
        return np.nan
    st = np.clip(d.start_s.to_numpy(dtype=int), 0, len(sleep_s) - 1)
    return float(d.area.to_numpy()[sleep_s[st]].sum() / 60 / tst_h) if len(d) else 0.0


def hypoxic_burden(spo2: np.ndarray, event_end_s: np.ndarray, sleep_s: np.ndarray, pre: int = 100,
                   post: int = 100) -> tuple[float, tuple[int, int]]:
    """Hypoxic burden (%·min/h) after Azarbarzin et al. (2019). Returns (HB, search window relative to the
    event end in seconds)."""
    s = _fill(spo2)
    n = len(s)
    tst_h = sleep_s.sum() / 3600
    ends = np.asarray(event_end_s, dtype=float)
    ends = ends[(ends >= pre) & (ends < n - post)].astype(int)
    if tst_h <= 0 or len(ends) == 0:
        return (0.0 if tst_h > 0 else np.nan), (0, 0)
    curves = np.stack([s[e - pre:e + post + 1] for e in ends])
    avg = uniform_filter1d(curves.mean(0), 5, mode="nearest")
    t = np.arange(-pre, post + 1)
    i_min = int(np.argmin(avg[pre - 30: pre + 60]) + pre - 30)          # nadir shortly after the event end
    i_start = i_min                                                     # last local peak before the nadir
    while i_start > 0 and avg[i_start - 1] >= avg[i_start]:
        i_start -= 1
    i_end = i_min                                                       # first local peak (recovery) after it
    while i_end < len(avg) - 1 and avg[i_end + 1] >= avg[i_end]:
        i_end += 1
    w0, w1 = int(t[i_start]), int(t[i_end])
    area_mask = np.zeros(n, bool)
    deficit = np.zeros(n)
    for e in ends:
        if not sleep_s[min(e, len(sleep_s) - 1)]:
            continue
        base = s[e - pre:e].max()
        a, b = max(0, e + w0), min(n, e + w1 + 1)
        d = np.clip(base - s[a:b], 0, None)
        # overlapping windows: keep the larger deficit per second (counted once)
        deficit[a:b] = np.maximum(deficit[a:b], d)
        area_mask[a:b] = True
    return float(deficit[area_mask].sum() / 60 / tst_h), (w0, w1)


def sleep_seconds(stages: np.ndarray, n_seconds: int, epoch_s: int = 30) -> np.ndarray:
    """1-Hz sleep mask from per-epoch stage labels."""
    sl = np.isin(np.asarray(stages), ["N1", "N2", "N3", "R"])
    m = np.repeat(sl, epoch_s)
    return np.pad(m, (0, max(0, n_seconds - len(m))))[:n_seconds]
