"""Leg-movement (LM) and periodic-limb-movement (PLM) detection from tibialis EMG.

Implements the standard scoring logic (AASM 2012 / WASM 2016, Ferri et al. - see ``book/``):

* **LM**: the rectified EMG envelope rises above the resting level by ``on_uv`` µV and ends when it
  stays below ``off_uv`` µV above rest for >= 0.5 s; duration 0.5-10 s (single leg).
* **Bilateral LM**: movements of both legs overlapping or separated by < 0.5 s are one movement
  (<= 15 s).
* **PLM series**: >= 4 consecutive LMs whose onset-to-onset intervals are within ``ioi`` seconds
  (this lab uses 5-90 s); LMs around respiratory events (-0.5 s .. +0.5 s of the event end) do not count.
* **PLM index (PLMI)** = PLMs that start during sleep / total sleep time.

The thresholds are tuned on training people only (``Mehrshad/07``) because the EMG amplitude scale of
this lab's amplifier differs from the textbook 8 µV / 2 µV values.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import percentile_filter, uniform_filter1d

from .config import EPOCH_S

ENV_FS = 16  # envelope rate (Hz)
# threshold settings scanned in Mehrshad/07: onset level (µV above rest) x relative factor
GRID = tuple((on, rel) for on in (4, 6, 8, 10, 14, 18, 24, 32) for rel in (0, 2))
NOISY_REST_UV = 3.0  # leg resting level above which automatic PLM scoring is unreliable (Mehrshad/07)
DEAD_REST_UV = 0.05  # below this the channel is flat / disconnected
# Leg-quality gating: when one leg is noisy (> NOISY_REST_UV) or dead and the other is good, detect on the
# good leg only instead of merging the false detections of the bad one (decided in Mehrshad/07).
GATE_LEGS = True


def leg_envelope(x: np.ndarray, fs: float, win_s: float = 0.25) -> np.ndarray:
    """Moving RMS of the (already 10-Hz high-passed) leg EMG, sampled at ``ENV_FS`` Hz, in µV."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))
    w = max(1, int(win_s * fs))
    rms = np.sqrt(uniform_filter1d(x ** 2, w, mode="nearest"))
    step = int(round(fs / ENV_FS))
    return rms[::step]


def resting_level(env: np.ndarray, win_s: float = 30.0, q: float = 10) -> np.ndarray:
    """Running low percentile of the envelope = resting muscle activity."""
    k = int(win_s * ENV_FS) | 1
    coarse = percentile_filter(env[::4], q, size=max(3, k // 4), mode="nearest")
    return np.repeat(coarse, 4)[: len(env)]


def detect_lm(env: np.ndarray, rest: np.ndarray, on_uv: float, off_uv: float, rel: float = 0.0,
              min_s: float = 0.5, max_s: float = 10.0, min_quiet_s: float = 0.5) -> pd.DataFrame:
    """Hysteresis detector: returns ``onset_s, duration_s`` of single-leg movements.

    The onset level is ``rest + max(on_uv, rel * rest)``: on noisy legs (e.g. ECG contamination, high
    resting level) the relative term takes over, on clean legs the absolute µV threshold applies.
    """
    above_on = env > rest + np.maximum(on_uv, rel * rest)
    above_off = env > rest + np.maximum(off_uv, rel * rest / 4)
    n = len(env)
    quiet = int(min_quiet_s * ENV_FS)
    out = []
    i = 0
    idx_on = np.flatnonzero(above_on)
    while len(idx_on):
        s = idx_on[0]
        # walk forward until the envelope stays below the offset level for `quiet` samples
        j = s
        below = 0
        while j < n and below < quiet:
            below = below + 1 if not above_off[j] else 0
            j += 1
        e = j - below
        dur = (e - s) / ENV_FS
        if min_s <= dur <= max_s:
            out.append((s / ENV_FS, dur))
        idx_on = idx_on[idx_on >= j]
        i += 1
    return pd.DataFrame(out, columns=["onset_s", "duration_s"])


def merge_bilateral(left: pd.DataFrame, right: pd.DataFrame, gap_s: float = 0.5, max_s: float = 15.0) -> pd.DataFrame:
    ev = pd.concat([left, right]).sort_values("onset_s").to_numpy()
    merged = []
    for s, d in ev:
        e = s + d
        if merged and s - merged[-1][1] < gap_s:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    out = pd.DataFrame([(s, e - s) for s, e in merged], columns=["onset_s", "duration_s"])
    return out[out.duration_s <= max_s].reset_index(drop=True)


def plm_mask(lm: pd.DataFrame, resp_end_s: np.ndarray | None = None, ioi=(5.0, 90.0), min_n: int = 4,
             resp_window=(-0.5, 0.5)) -> np.ndarray:
    """Boolean mask: which LMs belong to a PLM series (respiratory-related LMs break/never join a series)."""
    on = lm["onset_s"].to_numpy()
    resp = np.zeros(len(on), bool)
    if resp_end_s is not None and len(resp_end_s) and len(on):
        ends = np.sort(resp_end_s)
        k = np.searchsorted(ends, on)
        for kk in (k - 1, k):
            kk = np.clip(kk, 0, len(ends) - 1)
            d = on - ends[kk]
            resp |= (d >= resp_window[0]) & (d <= resp_window[1])
    mask = np.zeros(len(on), bool)
    start = 0
    while start < len(on):
        if resp[start]:
            start += 1
            continue
        stop = start
        while stop + 1 < len(on) and not resp[stop + 1] and ioi[0] <= on[stop + 1] - on[stop] <= ioi[1]:
            stop += 1
        if stop - start + 1 >= min_n:
            mask[start:stop + 1] = True
        start = stop + 1
    return mask


def _usable_legs(leg_l, leg_r, fs: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """(envelope, resting level) of every leg channel that carries a signal."""
    out = []
    for x in (leg_l, leg_r):
        if x is None or not np.isfinite(x).any() or np.nanstd(x) == 0:
            continue
        env = leg_envelope(x, fs)
        out.append((env, resting_level(env)))
    return out


def _good(rest: np.ndarray) -> bool:
    return DEAD_REST_UV < float(np.median(rest)) <= NOISY_REST_UV


def leg_rest_levels(leg_l, leg_r, fs: float) -> list[float]:
    """Median resting level (µV) of each usable leg channel - the per-leg quality indicator."""
    return [float(np.median(r)) for _, r in _usable_legs(leg_l, leg_r, fs)]


def _combine(sides: list[pd.DataFrame]) -> pd.DataFrame:
    if not sides:
        return pd.DataFrame({"onset_s": pd.Series(dtype=float), "duration_s": pd.Series(dtype=float)})
    return merge_bilateral(sides[0], sides[1]) if len(sides) == 2 else sides[0]


def night_lms(leg_l: np.ndarray, leg_r: np.ndarray, fs: float, on_uv: float, off_uv: float,
              rel: float = 0.0) -> pd.DataFrame:
    return _combine([detect_lm(env, rest, on_uv, off_uv, rel) for env, rest in _usable_legs(leg_l, leg_r, fs)])


def detect_grid(leg_l: np.ndarray, leg_r: np.ndarray, fs: float, grid=GRID, gate: bool | None = None) -> tuple[dict, float]:
    """Leg movements at every threshold setting of ``grid`` (offset level = onset / 4).

    Returns ``({(on_uv, rel): LM table}, leg_rest_uv)``. ``leg_rest_uv`` is the larger median resting level
    of the two legs - the signal-quality indicator of Mehrshad/07 (NaN without a usable leg channel).
    ``gate`` (default ``GATE_LEGS``): use only the good leg when the other one is noisy or dead.
    """
    legs = _usable_legs(leg_l, leg_r, fs)
    rest = float(max(np.median(r) for _, r in legs)) if legs else np.nan
    if (GATE_LEGS if gate is None else gate):
        good = [lg for lg in legs if _good(lg[1])]
        if good:
            legs = good
    return {(on, rel): _combine([detect_lm(env, r, on, on / 4, rel) for env, r in legs]) for on, rel in grid}, rest


def epoch_counts(lms: dict, n_ep: int, resp_end_s: np.ndarray | None = None) -> pd.DataFrame:
    """Per-30-s-epoch counts of detected LMs (``lm_<on>_<rel>``) and of LMs inside a PLM series
    (``plm_<on>_<rel>``) for every setting in ``lms`` (from :func:`detect_grid`).

    ``resp_end_s`` = ends of scored respiratory events; ``None`` for fully automatic use (no exclusion).
    """
    cols = {}
    for (on, rel), lm in lms.items():
        e = (lm["onset_s"].to_numpy(dtype=float) // EPOCH_S).astype(int)
        ok = (e >= 0) & (e < n_ep)
        mask = plm_mask(lm, resp_end_s) if len(lm) else np.zeros(0, bool)
        cols[f"lm_{on}_{rel}"] = np.bincount(e[ok], minlength=n_ep)[:n_ep]
        cols[f"plm_{on}_{rel}"] = np.bincount(e[mask & ok], minlength=n_ep)[:n_ep]
    return pd.DataFrame(cols)


def plm_context(df: pd.DataFrame, group: str | None = None) -> pd.DataFrame:
    """Add the PLM counts of the 2 epochs before/after (a PLM series spans several epochs)."""
    g = df.groupby(group) if group else None
    ctx = {}
    for c in [c for c in df.columns if c.startswith("plm_") and not c.endswith(("_lag1", "_lag2", "_lead1", "_lead2"))]:
        for k in (1, 2):
            ctx[f"{c}_lag{k}"] = g[c].shift(k) if g is not None else df[c].shift(k)
            ctx[f"{c}_lead{k}"] = g[c].shift(-k) if g is not None else df[c].shift(-k)
    return pd.concat([df, pd.DataFrame(ctx, index=df.index)], axis=1)


def plm_cache_name() -> str:
    """Cache name of the per-epoch PLM table for the current leg mode (gated / both legs)."""
    return "plm_counts_gated" if GATE_LEGS else "plm_counts"


def leg_quality(leg_l, leg_r, fs: float, gate: bool | None = None) -> str:
    """Leg-EMG quality label for reports: 'ok', 'one leg noisy or flat - PLM index from the other leg',
    or 'no usable leg (noisy or flat) - PLM index unreliable, review manually'."""
    levels = leg_rest_levels(leg_l, leg_r, fs)
    good = sum(DEAD_REST_UV < r <= NOISY_REST_UV for r in levels)
    if levels and good == len(levels) == 2:
        return "ok"
    if good >= 1 and (GATE_LEGS if gate is None else gate):
        return "one leg noisy or flat - PLM index from the other leg"
    return "no usable leg (noisy or flat) - PLM index unreliable, review manually"


def recording_plm_table(rec_id: str) -> pd.DataFrame:
    """Training table of the PLM count model for one night of the anonymised dataset.

    Detector counts are computed **without** any technician input (fully automatic, as for a new EDF);
    ``n_plm_ref`` = technician-scored PLMs (P-Marker) starting in the epoch; ``lm_scored`` tells whether the
    technicians scored leg movements in this night at all.
    """
    from . import dataset
    meta = dataset.load_meta(rec_id)
    n = len(dataset.epoch_grid(dataset.load_hypnogram(rec_id), meta["duration_s"]))
    exg, fs, names = dataset.load_signals(rec_id, "exg", mmap=False)
    L, R = exg[names.index("LEG_L")].astype(float), exg[names.index("LEG_R")].astype(float)
    lms, rest = detect_grid(L, R, fs)
    df = epoch_counts(lms, n)
    df["n_good_legs"] = sum(DEAD_REST_UV < r <= NOISY_REST_UV for r in leg_rest_levels(L, R, fs))
    ev = dataset.load_events(rec_id)
    ref = ev[ev.family == "limb"]
    e = (ref.loc[ref.type == "P-Marker", "onset_s"].to_numpy(dtype=float) // EPOCH_S).astype(int)
    e = e[(e >= 0) & (e < n)]
    df.insert(0, "rec_id", rec_id)
    df.insert(1, "epoch", np.arange(n))
    df["leg_rest_uv"] = rest
    df["n_plm_ref"] = np.bincount(e, minlength=n)[:n]
    df["lm_scored"] = len(ref) > 0
    return df


def match_events(pred: pd.DataFrame, ref: pd.DataFrame, tol_s: float = 0.5) -> tuple[int, int, int]:
    """Greedy one-to-one matching by overlap (with ``tol_s`` slack). Returns (TP, FP, FN)."""
    if not len(pred) or not len(ref):
        return 0, len(pred), len(ref)
    ps, pe = pred.onset_s.to_numpy() - tol_s, (pred.onset_s + pred.duration_s).to_numpy() + tol_s
    rs = ref.onset_s.to_numpy()
    re_ = (ref.onset_s + ref.duration_s).to_numpy()
    used = np.zeros(len(ref), bool)
    tp = 0
    order = np.argsort(rs)
    rs, re_ = rs[order], re_[order]
    for a, b in zip(ps, pe):
        lo = np.searchsorted(re_, a)  # candidates whose end is after a
        for j in range(max(0, lo - 2), min(len(rs), lo + 5)):
            if not used[j] and rs[j] <= b and re_[j] >= a:
                used[j] = True
                tp += 1
                break
    return tp, len(pred) - tp, len(ref) - tp
