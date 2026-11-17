"""Anonymised dataset: on-disk layout, loaders and clinical-index computation.

Layout (outside git, built by ``scripts/build_dataset.py``)::

    DATASET_ROOT/
      recordings.csv                 one row per night: IDs, cohort, study type, demographics, indices
      recordings/<rec_id>/
        meta.json                    channels, sampling rates, durations, study type, demographics
        exg.npy     float16 [11, n]  EEG x6, EOG x2, chin EMG, leg EMG x2      @ 128 Hz
        ecg.npy     float16 [1, n]   ECG lead II                              @ 256 Hz
        resp.npy    float32 [6, n]   nasal pressure, thermistor, effort x3, snore envelope @ 32 Hz
        slow.npy    float32 [3, n]   SpO2 (%), heart rate (bpm), body position code        @ 1 Hz
        events.parquet               onset_s, duration_s, family, type, value, origin
        hypnogram.parquet            epoch, onset_s, stage (W/N1/N2/N3/R/A), [stage_auto]
        events_auto.parquet          DOMINO automatic scoring (DOMINO cohort only, for benchmarking)

All times are seconds from the recording start ``t0``; no names or calendar dates are stored.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (CACHE_ROOT, DATASET_ROOT, ECG_FS, EEG_CHANNELS, EOG_CHANNELS, EPOCH_S, EXG_FS, RESP_FS,
                     SLEEP_STAGES, SLOW_FS)

GROUPS = {
    "exg": (EEG_CHANNELS + EOG_CHANNELS + ["CHIN", "LEG_L", "LEG_R"], EXG_FS, np.float16),
    "ecg": (["ECG"], ECG_FS, np.float16),
    "resp": (["FLOW_PRESSURE", "FLOW_THERM", "THORAX", "RIP_THORAX", "RIP_ABDOMEN", "SNORE_ENV"], RESP_FS, np.float32),
    "slow": (["SPO2", "HR", "POSITION"], SLOW_FS, np.float32),
}
APNEA_TYPES = ["Obstructive Apnea", "Central Apnea", "Mixed Apnea"]
AH_TYPES = APNEA_TYPES + ["Hypopnea"]


# --------------------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------------------
def rec_dir(rec_id: str, root: Path = DATASET_ROOT) -> Path:
    return Path(root) / "recordings" / rec_id


def save_recording(rec_id: str, meta: dict, signals: dict[str, np.ndarray], events: pd.DataFrame,
                   hypnogram: pd.DataFrame, events_auto: pd.DataFrame | None = None,
                   root: Path = DATASET_ROOT) -> None:
    d = rec_dir(rec_id, root)
    d.mkdir(parents=True, exist_ok=True)
    meta = dict(meta)
    meta["groups"] = {}
    for g, (chans, fs, dtype) in GROUPS.items():
        n = int(np.floor(meta["duration_s"] * fs))
        arr = np.full((len(chans), n), np.nan, dtype=dtype)
        present = []
        for i, c in enumerate(chans):
            if c in signals and signals[c] is not None:
                x = signals[c]
                m = min(n, len(x))
                arr[i, :m] = x[:m]
                present.append(c)
        np.save(d / f"{g}.npy", arr)
        meta["groups"][g] = {"channels": chans, "fs": fs, "present": present, "n_samples": n}
    events.to_parquet(d / "events.parquet", index=False)
    hypnogram.to_parquet(d / "hypnogram.parquet", index=False)
    if events_auto is not None:
        events_auto.to_parquet(d / "events_auto.parquet", index=False)
    (d / "meta.json").write_text(json.dumps(meta, indent=1, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.ndarray,)):
        return o.tolist()
    return str(o)


# --------------------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------------------
def recordings(root: Path = DATASET_ROOT, reviewed_only: bool = False) -> pd.DataFrame:
    """One row per night. If ``label_audit.csv`` exists (``scripts/audit_labels.py``), its review status is
    merged in: ``labels_reviewed`` is False for nights whose scoring is DOMINO's untouched automatic analysis.
    ``reviewed_only=True`` requires the audit and keeps only explicitly reviewed nights.
    Missing statuses are unreviewed; duplicate IDs and invalid statuses are rejected."""
    rec = pd.read_csv(Path(root) / "recordings.csv")
    audit = Path(root) / "label_audit.csv"
    if audit.exists():
        a = pd.read_csv(audit)[["rec_id", "labels_reviewed", "review_evidence"]]
        if not a["labels_reviewed"].dropna().isin([True, False]).all():
            raise ValueError("label_audit.csv contains invalid review statuses")
        rec = rec.merge(a, on="rec_id", how="left", validate="one_to_one")
        rec["labels_reviewed"] = rec["labels_reviewed"].eq(True)
    else:
        if reviewed_only:
            raise FileNotFoundError("Run scripts/audit_labels.py before requesting reviewed recordings")
        rec["labels_reviewed"] = False
    if reviewed_only:
        rec = rec[rec["labels_reviewed"]].reset_index(drop=True)
    return rec


def load_meta(rec_id: str, root: Path = DATASET_ROOT) -> dict:
    return json.loads((rec_dir(rec_id, root) / "meta.json").read_text(encoding="utf-8"))


def load_signals(rec_id: str, group: str, channels: list[str] | None = None, root: Path = DATASET_ROOT,
                 mmap: bool = True) -> tuple[np.ndarray, float, list[str]]:
    """Return ``(array [n_ch, n], fs, channel_names)`` for one channel group."""
    meta = load_meta(rec_id, root)["groups"][group]
    arr = np.load(rec_dir(rec_id, root) / f"{group}.npy", mmap_mode="r" if mmap else None)
    names = meta["channels"]
    if channels is not None:
        idx = [names.index(c) for c in channels]
        arr, names = arr[idx], channels
    return arr, meta["fs"], names


def load_events(rec_id: str, root: Path = DATASET_ROOT, auto: bool = False) -> pd.DataFrame:
    p = rec_dir(rec_id, root) / ("events_auto.parquet" if auto else "events.parquet")
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def load_hypnogram(rec_id: str, root: Path = DATASET_ROOT) -> pd.DataFrame:
    return pd.read_parquet(rec_dir(rec_id, root) / "hypnogram.parquet")


# --------------------------------------------------------------------------------------
# epoch grid helpers
# --------------------------------------------------------------------------------------
def epoch_grid(hyp: pd.DataFrame, duration_s: float) -> pd.DataFrame:
    """Regular 30-s grid over the whole recording with the scored stage (``'?'`` if unscored)."""
    n = int(duration_s // EPOCH_S)
    grid = pd.DataFrame({"epoch": np.arange(n), "onset_s": np.arange(n) * EPOCH_S, "stage": "?"})
    h = hyp[(hyp["epoch"] >= 0) & (hyp["epoch"] < n)].drop_duplicates("epoch", keep="last")
    grid.loc[h["epoch"].to_numpy(), "stage"] = h["stage"].to_numpy()
    return grid


def event_epochs(events: pd.DataFrame, n_epochs: int) -> np.ndarray:
    """Epoch index in which each event *starts* (AASM counting convention)."""
    return np.clip((events["onset_s"].to_numpy() // EPOCH_S).astype(int), -1, n_epochs)


# --------------------------------------------------------------------------------------
# clinical indices (computed identically for both cohorts)
# --------------------------------------------------------------------------------------
def clinical_indices(hyp: pd.DataFrame, events: pd.DataFrame, slow: np.ndarray | None, duration_s: float,
                     until_s: float | None = None) -> dict:
    """AASM-style summary of one night (optionally only the part before ``until_s``, e.g. CPAP onset)."""
    grid = epoch_grid(hyp, duration_s)
    if until_s is not None:
        grid = grid[grid["onset_s"] < until_s]
    st = grid["stage"].to_numpy()
    sleep = np.isin(st, SLEEP_STAGES)
    scored = np.isin(st, ["W"] + SLEEP_STAGES)
    tst_h = sleep.sum() * EPOCH_S / 3600
    out: dict[str, float] = {"TRT_min": scored.sum() * EPOCH_S / 60, "TST_min": tst_h * 60}
    out["SE_pct"] = 100 * sleep.sum() / scored.sum() if scored.sum() else np.nan
    first_scored = np.argmax(scored) if scored.any() else None
    first_sleep = np.argmax(sleep) if sleep.any() else None
    out["SL_min"] = (first_sleep - first_scored) * EPOCH_S / 60 if first_sleep is not None else np.nan
    rem = np.where(st == "R")[0]
    out["REML_min"] = (rem[0] - first_sleep) * EPOCH_S / 60 if len(rem) and first_sleep is not None else np.nan
    for s in SLEEP_STAGES:
        out[f"{s}_pct_TST"] = 100 * (st == s).sum() / sleep.sum() if sleep.sum() else np.nan

    ev = events.copy()
    if until_s is not None:
        ev = ev[ev["onset_s"] < until_s]
    ep = event_epochs(ev, len(st) + 1) if len(ev) else np.array([], int)
    ev_stage = np.where((ep >= 0) & (ep < len(st)), st[np.clip(ep, 0, max(len(st) - 1, 0))], "?") if len(st) else ep.astype(str)
    in_sleep = np.isin(ev_stage, SLEEP_STAGES)
    evs = ev[in_sleep]

    def rate(mask) -> float:
        return float(mask.sum()) / tst_h if tst_h > 0 else np.nan

    t = evs["type"] if len(evs) else pd.Series([], dtype=object)
    out["n_OA"] = int((t == "Obstructive Apnea").sum())
    out["n_CA"] = int((t == "Central Apnea").sum())
    out["n_MA"] = int((t == "Mixed Apnea").sum())
    out["n_H"] = int((t == "Hypopnea").sum())
    out["n_RERA"] = int((t == "RERA").sum())
    out["AHI"] = rate(t.isin(AH_TYPES))
    out["AI"] = rate(t.isin(APNEA_TYPES))
    out["OAI"] = rate(t == "Obstructive Apnea")
    out["CAI"] = rate(t == "Central Apnea")
    out["HI"] = rate(t == "Hypopnea")
    out["RDI"] = rate(t.isin(AH_TYPES + ["RERA"]))
    fam = evs["family"] if len(evs) else pd.Series([], dtype=object)
    out["ODI"] = rate(fam == "desaturation")
    out["ArI"] = rate(fam == "arousal")
    out["PLMI"] = rate(t == "P-Marker")
    # stage / position specific AHI
    ah = t.isin(AH_TYPES).to_numpy()
    ev_st = ev_stage[in_sleep]
    rem_h = (st == "R").sum() * EPOCH_S / 3600
    nrem_h = np.isin(st, ["N1", "N2", "N3"]).sum() * EPOCH_S / 3600
    out["AHI_REM"] = (ah & (ev_st == "R")).sum() / rem_h if rem_h > 0.25 else np.nan
    out["AHI_NREM"] = (ah & (ev_st != "R")).sum() / nrem_h if nrem_h > 0.25 else np.nan
    if slow is not None and slow.shape[1]:
        spo2, pos = slow[0], slow[2]
        sec = np.arange(len(spo2))
        sleep_sec = np.zeros(len(spo2), bool)
        for e in np.where(sleep)[0]:
            sleep_sec[e * EPOCH_S:(e + 1) * EPOCH_S] = True
        if until_s is not None:
            sleep_sec &= sec < until_s
        s = spo2[sleep_sec]
        s = s[np.isfinite(s)]
        out["SpO2_mean"] = float(np.mean(s)) if len(s) else np.nan
        out["SpO2_min"] = float(np.min(s)) if len(s) else np.nan
        out["T90_pct"] = 100 * float(np.mean(s < 90)) if len(s) else np.nan
        supine_sleep_h = np.sum(sleep_sec & (pos == 0)) / 3600
        nonsup_sleep_h = np.sum(sleep_sec & np.isfinite(pos) & (pos > 0)) / 3600
        on = np.clip(evs["onset_s"].to_numpy().astype(int), 0, len(pos) - 1)
        ev_pos = pos[on] if len(on) else np.array([])
        out["supine_pct_TST"] = 100 * supine_sleep_h / tst_h if tst_h else np.nan
        out["AHI_supine"] = (ah & (ev_pos == 0)).sum() / supine_sleep_h if supine_sleep_h > 0.25 else np.nan
        out["AHI_nonsupine"] = (ah & (ev_pos > 0)).sum() / nonsup_sleep_h if nonsup_sleep_h > 0.25 else np.nan
    return out


def severity(ahi: float) -> str:
    if not np.isfinite(ahi):
        return "unknown"
    return "normal" if ahi < 5 else "mild" if ahi < 15 else "moderate" if ahi < 30 else "severe"


def cached_table(name: str, fn, rec_ids, n_jobs: int = 8) -> pd.DataFrame:
    """``concat(fn(rec_id) for rec_id in rec_ids)``, cached as ``CACHE_ROOT/<name>.parquet``.

    The cache is reused when it covers all requested recordings and recomputed otherwise.
    """
    path = Path(CACHE_ROOT) / f"{name}.parquet"
    rec_ids = list(rec_ids)
    if path.exists():
        df = pd.read_parquet(path)
        if set(rec_ids) <= set(df.rec_id):
            return df[df.rec_id.isin(rec_ids)].reset_index(drop=True)
    from joblib import Parallel, delayed

    def one(rid):
        import warnings
        warnings.filterwarnings("ignore")
        return fn(rid)
    df = pd.concat(Parallel(n_jobs=n_jobs)(delayed(one)(r) for r in rec_ids), ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


# --------------------------------------------------------------------------------------
# label review audit
# --------------------------------------------------------------------------------------
STAGES5 = ["W", "N1", "N2", "N3", "R"]


def review_features(rec_id: str, root: Path = DATASET_ROOT) -> dict:
    """Evidence on whether a technician reviewed the scoring of one night.

    DOMINO nights keep the automatic analysis next to the final scoring, so review can be measured
    directly: share of final respiratory events that are untouched automatic markers, number of automatic
    respiratory markers deleted, and agreement of the final hypnogram with the automatic one.
    For every night (also exports, which have no automatic copy) the *fingerprint* of an unreviewed
    DOMINO analysis is measured: no REM at all (the automatic stager never scores REM) and respiratory
    events that are mostly fixed 10.0-s automatic RERA markers.
    """
    ev = load_events(rec_id, root)
    resp = ev[ev["family"] == "respiratory"] if len(ev) else ev
    hyp = load_hypnogram(rec_id, root)
    sleep = hyp[hyp["stage"].isin(SLEEP_STAGES)]
    out = {"rec_id": rec_id, "n_resp": len(resp),
           "rem_pct": 100 * (sleep["stage"] == "R").mean() if len(sleep) else np.nan,
           "rera10_share": float(((resp["type"] == "RERA") & (resp["duration_s"].round(2) == 10.0)).mean()) if len(resp) else np.nan}
    auto_p = rec_dir(rec_id, root) / "events_auto.parquet"
    if auto_p.exists() and "stage_auto" in hyp and hyp["stage_auto"].notna().any():
        auto = load_events(rec_id, root, auto=True)
        ar = auto[auto["family"] == "respiratory"]
        out["resp_untouched_share"] = float((resp["origin"] == "auto").mean()) if len(resp) else np.nan
        out["resp_auto_deleted"] = int(len(ar) - (resp["origin"] == "auto").sum())
        h = hyp[hyp["stage_auto"].notna() & hyp["stage"].isin(STAGES5)]
        out["stage_agreement_with_auto"] = float((h["stage"] == h["stage_auto"]).mean())
    return out


def fingerprint_unreviewed(f: pd.DataFrame) -> pd.Series:
    """Fingerprint of an unreviewed DOMINO analysis (validated on DOMINO nights in data/06)."""
    return (f["rem_pct"] == 0) & (f["rera10_share"] >= 0.5)


def label_audit(rec_ids, root: Path = DATASET_ROOT) -> pd.DataFrame:
    """``labels_reviewed`` per night: direct file evidence where available, otherwise the fingerprint."""
    f = pd.DataFrame([review_features(r, root) for r in rec_ids])
    direct = f["stage_agreement_with_auto"].notna() if "stage_agreement_with_auto" in f else pd.Series(False, index=f.index)
    unrev_direct = direct & (f.get("stage_agreement_with_auto") >= 0.99) & (f.get("resp_auto_deleted") == 0) & \
        ((f.get("resp_untouched_share") == 1) | (f["n_resp"] == 0))
    fp = fingerprint_unreviewed(f)
    f["labels_reviewed"] = ~np.where(direct, unrev_direct, fp)
    f["review_evidence"] = np.where(direct, "DOMINO files (automatic vs final scoring)", "fingerprint (no automatic copy)")
    f["fingerprint_unreviewed"] = fp
    return f
