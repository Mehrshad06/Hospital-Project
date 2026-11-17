"""Apply the trained models to a new night, given only its EDF file.

The EDF must come from DOMINO's *Export Raw Data* (either montage).  Signals are conditioned exactly as
for the training data (``scripts/build_dataset.py``), so features are identical - this was verified on
the training nights in ``Mehrshad/05_final_model_and_inference.ipynb``.

    from sleeplab.inference import NightPredictor
    res = NightPredictor.load("Mehrshad/models").predict("night.edf")
    res.summary      # AHI, severity, sleep time, arousal index, PLM index, ...
    res.epochs       # per-epoch stage and event probabilities, expected event counts
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import dataset, features, limb, models, oximetry
from .channels import EDF_ALIASES, EDF_DIFF, TARGET_FS, envelope, heart_rate_from_ecg, resample
from .config import EPOCH_S, RESP_FS, SLEEP_STAGES
from .export import ExportedNight

STAGES = ["W", "N1", "N2", "N3", "R"]
POS_EDF = {6: 0, 3: 1, 4: 2, 1: 3, 2: 4}  # EDF "Pos." code -> canonical (supine, left, right, prone, upright)


# --------------------------------------------------------------------------------------
# EDF -> canonical signal arrays
# --------------------------------------------------------------------------------------
def load_edf_signals(edf_path: Path) -> dict:
    night = ExportedNight(edf_path, None)
    info = night.edf_info()
    dur = info["duration_s"]
    labels = sorted({a for al in EDF_ALIASES.values() for a in al} | {x for pr in EDF_DIFF.values() for p in pr for x in p}
                    | {"SPO2", "Pos."})
    raw = night.read_edf_channels(labels)
    sig: dict[str, np.ndarray] = {}
    for canon, pairs in EDF_DIFF.items():
        pr = next((p for p in pairs if p[0] in raw and p[1] in raw), None)
        if pr:
            sig[canon] = resample(raw[pr[0]][0] - raw[pr[1]][0], raw[pr[0]][1], TARGET_FS[canon])
    for canon, aliases in EDF_ALIASES.items():
        lab = next((a for a in aliases if a in raw), None)
        if lab is None or canon in sig:
            continue
        x, fs = raw[lab]
        if canon == "SNORE":
            sig["SNORE_ENV"] = envelope(x, fs, RESP_FS)
        else:
            sig[canon] = resample(x, fs, TARGET_FS[canon])
    n1 = int(np.floor(dur))

    def per_second(lab: str, how: str = "mean") -> np.ndarray:
        if lab not in raw:
            return np.full(n1, np.nan, np.float32)
        x, fs = raw[lab]
        k = int(round(fs))
        m = min(n1, len(x) // k)
        blk = x[: m * k].reshape(m, k)
        v = np.nanmedian(blk, 1) if how == "median" else np.nanmean(blk, 1)
        return np.pad(v, (0, n1 - m), constant_values=np.nan).astype(np.float32)

    spo2 = per_second("SPO2")
    spo2[(spo2 < 50) | (spo2 > 100)] = np.nan
    pos = pd.Series(np.round(per_second("Pos.", "median"))).map(POS_EDF).ffill().to_numpy(np.float32)
    sig["SPO2"], sig["POSITION"] = spo2, pos
    sig["HR"] = heart_rate_from_ecg(sig["ECG"], TARGET_FS["ECG"], n1) if "ECG" in sig else np.full(n1, np.nan, np.float32)
    arrays = {}
    for g, (chans, fs, _dtype) in dataset.GROUPS.items():
        n = int(np.floor(dur * fs))
        arr = np.full((len(chans), n), np.nan, np.float32)
        for i, c in enumerate(chans):
            if c in sig:
                m = min(n, len(sig[c]))
                arr[i, :m] = sig[c][:m]
        arrays[g] = (arr, fs, chans)
    return {"arrays": arrays, "duration_s": dur, "montage": "A" if "F4:A1" in info["labels"] else "B",
            "present": sorted(sig)}


def edf_features(sig: dict) -> pd.DataFrame:
    (resp, rfs, rn), (slow, _, _), (exg, efs, en) = sig["arrays"]["resp"], sig["arrays"]["slow"], sig["arrays"]["exg"]
    n_ep = int(sig["duration_s"] // EPOCH_S)
    df = features.features_from_arrays(resp, rn, rfs, slow, exg, en, efs, n_ep)
    df.insert(0, "epoch", np.arange(n_ep))
    df.insert(1, "time_h", np.arange(n_ep) * EPOCH_S / 3600)
    return df


# --------------------------------------------------------------------------------------
# staging features (identical in training and inference)
# --------------------------------------------------------------------------------------
def yasa_probabilities(exg: np.ndarray, names: list[str], fs: float) -> pd.DataFrame:
    import mne
    import yasa
    sel = ["C4-M1" if np.isfinite(exg[names.index("C4-M1")]).any() else "C3-M2", "E1-M2", "CHIN"]
    data = np.nan_to_num(np.stack([exg[names.index(c)].astype(np.float64) for c in sel])) * 1e-6
    raw = mne.io.RawArray(data, mne.create_info(sel, fs, ch_types=["eeg", "eog", "emg"]), verbose=False)
    pr = yasa.SleepStaging(raw, eeg_name=sel[0], eog_name=sel[1], emg_name=sel[2]).predict_proba()
    pr = pr[STAGES].reset_index(drop=True)
    pr.columns = [f"yasa_{c}" for c in STAGES]
    pr.insert(0, "epoch", np.arange(len(pr)))
    return pr


def staging_table(feat: pd.DataFrame, yasa_prob: pd.DataFrame, group: str | None = None) -> pd.DataFrame:
    """EEG/EOG/EMG features + YASA probabilities + +-2 epoch context (per night if ``group`` is given)."""
    df = feat.merge(yasa_prob, on=[c for c in ["rec_id", "epoch"] if c in feat and c in yasa_prob], how="left")
    base = [c for c in df.columns if c.startswith(("eeg_", "eog_", "emg_")) and not c.endswith(("_lag1", "_lag2", "_lead1", "_lead2"))]
    src = [c for c in base if c.endswith(("_rel", "_log_power", "_log_rms", "_lr_corr", "_delta_beta", "_sef95"))]
    src += [c for c in df.columns if c.startswith("yasa_")]
    g = df.groupby(group) if group else None
    extra = {}
    for c in src:
        for k, name, sh in [(1, "lag", 1), (2, "lag", 2), (1, "lead", -1), (2, "lead", -2)]:
            col = f"{c}_{name}{k}"
            if col not in df.columns:
                extra[col] = g[c].shift(sh) if g is not None else df[c].shift(sh)
    return pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)


def staging_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(("eeg_", "eog_", "emg_", "yasa_"))] + ["time_h"]


# --------------------------------------------------------------------------------------
# predictor
# --------------------------------------------------------------------------------------
@dataclass
class NightResult:
    epochs: pd.DataFrame
    summary: dict = field(default_factory=dict)


class NightPredictor:
    def __init__(self, bundle: dict):
        self.b = bundle

    @classmethod
    def load(cls, folder: Path) -> "NightPredictor":
        return cls(joblib.load(Path(folder) / "sleeplab_models.joblib"))

    def predict(self, edf_path: Path) -> NightResult:
        sig = load_edf_signals(edf_path)
        feat = edf_features(sig)
        exg, efs, en = sig["arrays"]["exg"]
        yp = yasa_probabilities(exg, en, efs)
        st = staging_table(feat, yp)
        P = self.b["stager"].predict_proba(st[self.b["stager_features"]])
        ep = feat[["epoch", "time_h"]].copy()
        for i, s in enumerate(STAGES):
            ep[f"p_{s}"] = P[:, i]
        ep["stage"] = np.array(STAGES)[P.argmax(1)]
        Xa = feat.reindex(columns=self.b["apnea_features"])
        ep["p_event"] = self.b["apnea_clf"].predict_proba(Xa)[:, 1]
        ep["expected_events"] = self.b["apnea_count"].predict(Xa)
        sleep = ep.stage.isin(SLEEP_STAGES)
        tst_h = sleep.sum() * EPOCH_S / 3600
        per_h = lambda col: float(ep.loc[sleep, col].sum() / tst_h) if tst_h > 0 else np.nan
        ahi_raw = per_h("expected_events")
        ahi = float(models.apply_ahi_calibration(ahi_raw, self.b.get("ahi_calibration"))) if np.isfinite(ahi_raw) else np.nan
        spo2 = sig["arrays"]["slow"][0][0]
        s_ = features.clean_spo2(spo2)[: len(ep) * EPOCH_S]
        s_ = np.pad(s_, (0, len(ep) * EPOCH_S - len(s_)), constant_values=np.nan).reshape(len(ep), EPOCH_S)
        with np.errstate(all="ignore"):
            ep["spo2"] = np.where(np.isfinite(s_).any(1), np.nanmin(np.where(np.isfinite(s_), s_, np.inf), 1), np.nan)
        cal = self.b.get("ahi_calibration")
        calib = lambda v: float(models.apply_ahi_calibration(v, cal)) if np.isfinite(v) else np.nan  # noqa: E731
        summary = {
            "recording_hours": round(sig["duration_s"] / 3600, 2), "montage": sig["montage"],
            "total_sleep_time_min": round(tst_h * 60, 1),
            "sleep_efficiency_pct": float(100 * sleep.mean()),
            **{f"{s}_pct_of_sleep": round(100 * (ep.stage == s).sum() / max(sleep.sum(), 1), 1) for s in SLEEP_STAGES},
            "estimated_AHI": ahi, "estimated_severity": dataset.severity(ahi),
            "estimated_AHI_before_calibration": round(ahi_raw, 1),
            **self._ahi_uncertainty(ahi),
            **self._sub_indices(ep, feat, sleep, calib),
            "epochs_with_event_pct": round(100 * float((ep.loc[sleep, "p_event"] >= 0.5).mean()), 1),
            "mean_SpO2": round(float(np.nanmean(spo2)), 1), "min_SpO2": round(float(np.nanmin(spo2)), 1) if np.isfinite(spo2).any() else None,
            **self._oximetry(spo2, ep),
        }
        n_ep = len(feat)
        if "arousal_count" in self.b:  # bundles trained before notebook 06 have no arousal model
            af = features.arousal_features(exg, en, efs, sig["arrays"]["slow"][0], n_ep)
            Xr = pd.concat([feat, af], axis=1).reindex(columns=self.b["arousal_features"])
            ep["expected_arousals"] = self.b["arousal_count"].predict(Xr)
            summary["estimated_arousal_index"] = round(per_h("expected_arousals"), 1)
        if "plm_count" in self.b:
            gate = self.b["meta"].get("leg_gating", False)       # same leg mode as in training
            L_, R_ = exg[en.index("LEG_L")], exg[en.index("LEG_R")]
            lms, rest = limb.detect_grid(L_, R_, efs, gate=gate)
            pc = limb.plm_context(limb.epoch_counts(lms, n_ep))
            Xp = pd.concat([feat, pc], axis=1).assign(leg_rest_uv=rest).reindex(columns=self.b["plm_features"])
            ep["expected_plm"] = self.b["plm_count"].predict(Xp)
            plmi = per_h("expected_plm")
            summary.update({
                "estimated_PLM_index": round(plmi, 1), "PLM_index_above_15": bool(plmi > 15),
                "leg_EMG_rest_uV": [round(r, 2) for r in limb.leg_rest_levels(L_, R_, efs)],
                "leg_EMG_quality": limb.leg_quality(L_, R_, efs, gate=gate)})
        if not (np.isfinite(ahi) and ahi >= 5):
            for k in ("positional_OSA_suggested", "REM_related_OSA_suggested"):
                if summary.get(k) is not None:
                    summary[k] = False
        summary["diagnoses"] = self._diagnoses(summary, tst_h)
        # Decisions use full precision; rounding is exclusively for display/export.
        for key in ("estimated_AHI", "sleep_efficiency_pct", "T90_pct_of_sleep"):
            if summary.get(key) is not None:
                summary[key] = round(summary[key], 1)
        summary.update({
            "channels_found": sig["present"], "model_version": self.b["meta"].get("version"),
            "note": "Research prototype - not a medical device. AHI assumes a diagnostic (non-CPAP) night. "
                    "Decisions use unrounded values; displayed indices are rounded.",
        })
        return NightResult(ep, summary)

    @staticmethod
    def _diagnoses(s: dict, tst_h: float) -> dict:
        """Diagnosis panel: the clinical rule on the automatic indices, which was selected by cross-validation
        over learned classifiers for every disorder and evaluated on locked test people (Mehrshad/10).
        ``probability`` only where an honest one exists (AHI-based, from the conformal residuals)."""
        if not np.isfinite(tst_h) or tst_h < 0.5:
            return {"note": "less than 30 min of automatic sleep - no diagnosis possible"}
        def compare(key, threshold, less=False):
            value = s.get(key)
            if value is None or not np.isfinite(value):
                return None
            return bool(value < threshold if less else value >= threshold)
        p = s.get("severity_probabilities", {})
        out = {
            "moderate_to_severe_OSA (AHI >= 15/h)": {"present": compare("estimated_AHI", 15),
                                                     "probability": round(p.get("moderate", 0) + p.get("severe", 0), 3) if p else None},
            "severe_OSA (AHI >= 30/h)": {"present": compare("estimated_AHI", 30), "probability": p.get("severe") if p else None},
            "sleep_related_hypoxemia (T90 >= 10 %)": {"present": compare("T90_pct_of_sleep", 10), "probability": None},
            "low_sleep_efficiency (< 85 %)": {"present": compare("sleep_efficiency_pct", 85, less=True), "probability": None},
            "positional_OSA (suggestion)": {"present": s.get("positional_OSA_suggested"), "probability": None},
            "REM_related_OSA (suggestion)": {"present": s.get("REM_related_OSA_suggested"), "probability": None},
        }
        tobool = lambda v: None if v is None else bool(v)  # noqa: E731  (numpy bools are not JSON-serialisable)
        for v in out.values():
            v["present"] = tobool(v["present"])
            v["probability"] = None if v["probability"] is None else float(v["probability"])
        if "estimated_PLM_index" in s:
            usable = (not s.get("leg_EMG_quality", "ok").startswith("no usable leg")
                      and s["estimated_PLM_index"] is not None and np.isfinite(s["estimated_PLM_index"]))
            out["PLMD_range (PLM index > 15/h)"] = {"present": bool(s["PLM_index_above_15"]) if usable else None, "probability": None,
                                                    **({} if usable else {"note": "no usable leg EMG - review manually"})}
        return out

    # ---- additions validated in Mehrshad/09 -----------------------------------------------------------
    def _ahi_uncertainty(self, ahi: float) -> dict:
        res = self.b.get("ahi_residuals")
        if not res or not np.isfinite(ahi):
            return {}
        lo, hi = models.ahi_interval(ahi, res, 0.10)
        p = models.severity_probabilities(ahi, res)[0]
        top = float(p.max())
        return {"AHI_90pct_interval": [round(float(lo), 1), round(float(hi), 1)],
                "severity_probabilities": {c: round(float(v), 3) for c, v in zip(models.SEVERITY_CLASSES, p)},
                "severity_confidence": "confident" if top >= 0.8 else "borderline - technician review recommended"}

    @staticmethod
    def _sub_indices(ep: pd.DataFrame, feat: pd.DataFrame, sleep: pd.Series, calib) -> dict:
        supine, nonsupine = features.position_masks(feat)
        conds = {"AHI_REM": sleep & (ep.stage == "R"), "AHI_NREM": sleep & ep.stage.isin(["N1", "N2", "N3"]),
                 "AHI_supine": sleep & supine, "AHI_nonsupine": sleep & nonsupine}
        out = {}
        for name, m in conds.items():
            h = m.sum() * EPOCH_S / 3600
            out[name] = calib(ep.loc[m, "expected_events"].sum() / h) if h > 0.25 else None
        pos = out["AHI_supine"] is not None and out["AHI_nonsupine"] is not None
        rem = out["AHI_REM"] is not None and out["AHI_NREM"] is not None
        out["positional_OSA_suggested"] = bool(pos and out["AHI_supine"] >= 2 * out["AHI_nonsupine"]) if pos else None
        out["REM_related_OSA_suggested"] = bool(rem and out["AHI_REM"] >= 2 * out["AHI_NREM"]) if rem else None
        for name in conds:
            if out[name] is not None:
                out[name] = round(out[name], 1)
        return out

    @staticmethod
    def _oximetry(spo2: np.ndarray, ep: pd.DataFrame) -> dict:
        s = features.clean_spo2(spo2)
        sl = oximetry.sleep_seconds(ep.stage.to_numpy(), len(s))
        if not (np.isfinite(s) & sl).any():
            return {"ODI3": None, "ODI4": None, "T90_pct_of_sleep": None,
                    "hypoxic_load_desaturation_area_pct_min_per_h": None}
        return {"ODI3": round(oximetry.odi(s, sl, 3), 1), "ODI4": round(oximetry.odi(s, sl, 4), 1),
                "T90_pct_of_sleep": oximetry.t90(s, sl),
                "hypoxic_load_desaturation_area_pct_min_per_h": round(oximetry.desaturation_area(s, sl), 1)}


def plot_report(res: NightResult, path: Path) -> Path:
    import matplotlib.pyplot as plt
    from . import plotting
    plotting.setup()
    ep = res.epochs
    extra = [c for c in ("expected_arousals", "expected_plm") if c in ep]
    ypos = {"W": 4, "R": 3, "N1": 2, "N2": 1, "N3": 0}
    n_ax = (4 if extra else 3) + ("spo2" in ep)
    fig, axes = plt.subplots(n_ax, 1, figsize=(12, 2.2 * n_ax), sharex=True, gridspec_kw={"height_ratios": [1.2] + [1] * (n_ax - 1)})
    axes[0].step(ep.time_h, ep.stage.map(ypos), where="post", color=plotting.SERIES[0], lw=1.2)
    axes[0].set_yticks(list(ypos.values()), list(ypos.keys())); axes[0].set_title("Automatic hypnogram")
    axes[1].fill_between(ep.time_h, ep.p_event, step="post", color=plotting.SERIES[1], alpha=0.7, lw=0)
    axes[1].set_ylim(0, 1); axes[1].set_ylabel("P(event)"); axes[1].set_title("Apnea/hypopnea probability per 30-s epoch")
    rate = lambda c: ep[c].rolling(120, min_periods=10, center=True).sum()
    axes[2].plot(ep.time_h, rate("expected_events"), color=plotting.SERIES[0])
    axes[2].set_ylabel("events / h"); axes[2].set_title("Local apnea/hypopnea rate (1-h window)")
    if extra:
        for i, (c, lab) in enumerate([("expected_arousals", "EEG arousals"), ("expected_plm", "periodic leg movements")]):
            if c in ep:
                axes[3].plot(ep.time_h, rate(c), color=plotting.SERIES[i], label=lab)
        axes[3].set_ylabel("events / h"); axes[3].set_title("Local arousal and PLM rate (1-h window)")
        axes[3].legend(loc="upper right", fontsize=8)
    if "spo2" in ep:
        axes[-1].plot(ep.time_h, ep.spo2, color=plotting.SERIES[0], lw=0.8)
        axes[-1].axhline(90, color=plotting.MUTED, ls="--", lw=0.8)
        axes[-1].set_ylabel("SpO2 (%)"); axes[-1].set_title("Oxygen saturation (30-s minimum)")
    axes[-1].set_xlabel("hours since start")
    s = res.summary
    ahi_txt = f"Estimated AHI {s['estimated_AHI']}/h"
    if "AHI_90pct_interval" in s:
        lo, hi = s["AHI_90pct_interval"]
        ahi_txt += f" (90 % interval {lo}-{hi})"
    title = (f"{ahi_txt} · {s['estimated_severity']}"
             + ("" if s.get("severity_confidence", "confident") == "confident" else " - borderline, review")
             + f" · TST {s['total_sleep_time_min']} min · SE {s['sleep_efficiency_pct']} %")
    if "estimated_arousal_index" in s:
        title += f"\nArousal index {s['estimated_arousal_index']}/h"
    if "estimated_PLM_index" in s:
        title += f" · PLM index {s['estimated_PLM_index']}/h" + {"ok": ""}.get(s["leg_EMG_quality"], " (" + s["leg_EMG_quality"].split(" - ")[0] + ")")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.savefig(path, bbox_inches="tight", dpi=130)
    plt.close(fig)
    return Path(path)


def json_safe(value):
    """Use JSON null for unavailable numeric results, including nested intervals."""
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_result(res: NightResult, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res.epochs.to_csv(out_dir / "epochs.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(json_safe(res.summary), indent=1, allow_nan=False), encoding="utf-8")
    plot_report(res, out_dir / "report.png")
