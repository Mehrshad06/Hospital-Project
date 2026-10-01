"""Build the anonymised, analysis-ready dataset from both data sources.

Sources (read-only):
  * EXPORT_ROOT/<1..25>/  - DOMINO exports: EDF (raw signals) + XLSX (scored analysis)   -> rec_id P01..P25
  * DOMINO_ROOT/          - native DOMINO database copied from the hospital PC            -> rec_id D001..

Outputs (local only, never committed):
  * PRIVATE_ROOT/id_key.csv            identity <-> ID key
  * DATASET_ROOT/recordings.csv        one row per night (IDs, cohort, study type, demographics, indices)
  * DATASET_ROOT/recordings/<rec_id>/  signals (.npy), events, hypnogram, meta (see sleeplab/dataset.py)

Usage:
    python scripts/build_dataset.py              # build everything that is missing
    python scripts/build_dataset.py --force      # rebuild all recordings
    python scripts/build_dataset.py --only P01 D005 --workers 1
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sleeplab import anonymize, config, dataset  # noqa: E402
from sleeplab.channels import EDF_ALIASES, EDF_DIFF, TARGET_FS, envelope, heart_rate_from_ecg, resample, shift_start  # noqa: E402
from sleeplab.domino import (FES_DIFF, FES_SIMPLE, FLOW_TYPES, DominoRecording, fes_start_delta,  # noqa: E402
                             read_anl, read_fes, resolve_name)
from sleeplab.export import ExportedNight  # noqa: E402

POS_EXPORT = {"Supine": 0, "Left": 1, "Right": 2, "Prone": 3, "Upright": 4}
POS_DOMINO = {5: 0, 2: 1, 3: 2, 0: 3, 1: 4, 4: 4}  # lage.anl code -> canonical (Prone,Upright,Left,Right,Upright,Supine)
AROUSAL_CODES = {0: "Arousal", 1: "Respiratory Arousal", 2: "PLM Arousal", 3: "SpO2 Arousal", 5: "LM Arousal",
                 6: "Arousal (EEG)", 7: "Respiratory Arousal (EEG)", 8: "PLM Arousal (EEG)", 9: "SpO2 Arousal (EEG)",
                 12: "Arousal (EMG)", 13: "Respiratory Arousal (EMG)", 14: "PLM Arousal (EMG)",
                 15: "SpO2 Arousal (EMG)", 23: "LM Arousal (EEG)", 24: "LM Arousal (EMG)", 25: "Arousal (Autonomic)",
                 26: "Respiratory Arousal (Autonomic)", 27: "PLM Arousal (Autonomic)", 28: "SpO2 Arousal (Autonomic)",
                 32: "LM Arousal (Autonomic)"}
PLM_CODES = {0: "I-Marker", 1: "P-Marker", 2: "LM Resp", 3: "LM Body Position"}
CARDIAC_CODES = {2: "Tachycardia (narrow QRS complex)", 3: "Asystole", 6: "Arrhythmia"}
EEG_EOG_RAW = {"F3", "F4", "C3", "C4", "O1", "O2", "M1", "M2", "A1", "A2", "E1", "E2", "EOG1", "EOG2"}  # stored inverted w.r.t. EDF
ERG_KEYS = {  # hospital report values kept (as report_*) for validation and patient-level analysis
    "AHI_SLEEP": "AHI", "RDI_SLEEP": "RDI", "APNOEA_SLEEP_INDEX": "AI", "OBSTRUCTIVE_SLEEP_INDEX": "OAI",
    "CENTRALE_SLEEP_INDEX": "CAI", "MIXED_SLEEP_INDEX": "MAI", "HYPOPNOEA_SLEEP_INDEX": "HI",
    "RERA_SLEEP_INDEX": "RERAI", "SLEEP_DURATION": "TST_min", "SLEEP_EFFICIENCY": "SE_pct",
    "TIB_DURATION": "TIB_min", "SLEEPLATENCY": "SL_min", "REM_LATENCY": "REML_min",
}


# ======================================================================================
# discovery
# ======================================================================================
def discover_export() -> list[dict]:
    out = []
    for k in range(1, 100):
        d = config.EXPORT_ROOT / str(k)
        if not d.is_dir():
            continue
        edfs = sorted(d.rglob("*.edf"), key=lambda p: p.stat().st_size)
        xls = sorted([p for p in d.rglob("*.xlsx") if not p.name.startswith("~$")], key=lambda p: p.stat().st_size)
        if not edfs or not xls:
            continue
        night = ExportedNight(edfs[-1], xls[-1])
        info = night.edf_info()
        import pyedflib
        with pyedflib.EdfReader(str(edfs[-1])) as f:
            pname = f.getHeader().get("patientname", "") or edfs[-1].stem
        out.append({"rec_id": f"P{k:02d}", "cohort": "export", "source": str(d), "edf": str(edfs[-1]),
                    "xlsx": str(xls[-1]), "name": pname.replace("_", " "), "dob": _parse_date(info["birthdate"]),
                    "t0": info["start"]})
    return out


def discover_domino() -> list[dict]:
    out = []
    for pdir in sorted(p for p in config.DOMINO_ROOT.iterdir() if p.is_dir()):
        m = re.match(r"^(.*)\.(\d{2}\.\d{2}\.\d{4})$", pdir.name)
        name, dob = (m.group(1), pd.to_datetime(m.group(2), format="%d.%m.%Y")) if m else (pdir.name, pd.NaT)
        for rd in sorted(pdir.glob("*/*")):
            if not rd.is_dir() or not (rd / "0" / "Filter").is_dir():
                continue
            r = DominoRecording(rd)
            if len(r.fes_files) < 10:
                continue
            hyp = r.hypnogram()
            if len(hyp) < 20:
                continue
            out.append({"cohort": "domino", "source": str(rd), "name": name, "dob": dob, "t0": hyp["start"].iloc[0]})
    out.sort(key=lambda r: r["t0"])
    for i, r in enumerate(out, 1):
        r["rec_id"] = f"D{i:03d}"
    return out


def _parse_date(s) -> pd.Timestamp:
    try:
        return pd.to_datetime(s)
    except Exception:
        return pd.NaT


def build_key(exp: list[dict], dom: list[dict]) -> pd.DataFrame:
    """Group nights into subjects (same person = matching name tokens and birth date)."""
    rows = sorted(exp + dom, key=lambda r: r["t0"])
    subjects: list[dict] = []
    for r in rows:
        for s in subjects:
            dob_ok = pd.isna(r["dob"]) or pd.isna(s["dob"]) or abs((r["dob"] - s["dob"]).days) <= 3 or \
                (r["dob"].month == s["dob"].month and r["dob"].day == s["dob"].day)
            if dob_ok and anonymize.same_person(r["name"], s["name"]):
                r["subject_id"] = s["subject_id"]
                break
        else:
            sid = f"S{len(subjects) + 1:03d}"
            subjects.append({"subject_id": sid, "name": r["name"], "dob": r["dob"]})
            r["subject_id"] = sid
    key = pd.DataFrame(rows)
    # the same night can exist in both sources (P01): keep the export, flag the DOMINO copy
    key["duplicate_of"] = ""
    for i, r in key[key.cohort == "domino"].iterrows():
        twin = key[(key.cohort == "export") & (key.subject_id == r.subject_id) &
                   ((key.t0 - r.t0).abs() < pd.Timedelta("20min"))]
        if len(twin):
            key.loc[i, "duplicate_of"] = twin.rec_id.iloc[0]
    return key


# ======================================================================================
# per-recording processing
# ======================================================================================
def _trend_to_1hz(times_s: np.ndarray, values: np.ndarray, n: int, lo: float, hi: float) -> np.ndarray:
    """Sample-and-hold resampling of value-change samples to a 1 Hz grid; out-of-range -> NaN."""
    out = np.full(n, np.nan, dtype=np.float32)
    if len(times_s) == 0:
        return out
    order = np.argsort(times_s)
    t, v = times_s[order], values[order].astype(float)
    v[(v < lo) | (v > hi)] = np.nan
    idx = np.searchsorted(t, np.arange(n), side="right") - 1
    ok = idx >= 0
    out[ok] = v[idx[ok]]
    # do not hold a value for more than 60 s (gaps / sensor off)
    gap = np.arange(n) - np.where(ok, t[np.clip(idx, 0, None)], -1e9)
    out[gap > 60] = np.nan
    return out


def _study_type(cpap_onset_s: float | None, first_sleep_s: float | None) -> str:
    if cpap_onset_s is None or not np.isfinite(cpap_onset_s):
        return "diagnostic"
    ref = first_sleep_s if first_sleep_s is not None else 0.0
    return "split-night" if cpap_onset_s - ref > 2 * 3600 else "titration"


def _hyp_to_epochs(times_s: np.ndarray, stages: np.ndarray) -> pd.DataFrame:
    ep = np.round(times_s / config.EPOCH_S).astype(int)
    df = pd.DataFrame({"epoch": ep, "onset_s": ep * config.EPOCH_S, "stage": stages})
    return df[df.epoch >= 0].drop_duplicates("epoch", keep="last").sort_values("epoch").reset_index(drop=True)


def _first_sleep_s(hyp: pd.DataFrame) -> float | None:
    s = hyp[hyp.stage.isin(config.SLEEP_STAGES)]
    return float(s.onset_s.iloc[0]) if len(s) else None


def process_export(r: dict) -> tuple:
    night = ExportedNight(r["edf"], r["xlsx"])
    info = night.edf_info()
    t0 = info["start"]
    dur = info["duration_s"]
    montage = "A" if "F4:A1" in info["labels"] else "B"
    labels = sorted({a for al in EDF_ALIASES.values() for a in al} |
                    {x for pairs in EDF_DIFF.values() for pr in pairs for x in pr})
    raw = night.read_edf_channels(labels)
    sig = {}
    for canon, pairs in EDF_DIFF.items():
        pr = next((p for p in pairs if p[0] in raw and p[1] in raw), None)
        if pr is not None:
            (xa, fs), (xb, _) = raw[pr[0]], raw[pr[1]]
            sig[canon] = resample(xa - xb, fs, TARGET_FS[canon])
    for canon, aliases in EDF_ALIASES.items():
        if canon in sig:
            continue
        lab = next((a for a in aliases if a in raw), None)
        if lab is None:
            continue
        x, fs = raw[lab]
        if canon == "SNORE":
            sig["SNORE_ENV"] = envelope(x, fs, config.RESP_FS)
        else:
            sig[canon] = resample(x, fs, TARGET_FS[canon])
    n1 = int(np.floor(dur))
    spo2 = night.trend("SpO2")
    pos = night.discrete("Position")
    tsec = lambda df, col="time": (df[col] - t0).dt.total_seconds().to_numpy()  # noqa: E731
    sig["SPO2"] = _trend_to_1hz(tsec(spo2), spo2["value"].to_numpy(), n1, 50, 100)
    sig["HR"] = heart_rate_from_ecg(sig["ECG"], TARGET_FS["ECG"], n1) if "ECG" in sig else np.full(n1, np.nan, np.float32)
    pos_codes = pos["value"].map(POS_EXPORT).astype(float).to_numpy()
    sig["POSITION"] = _trend_to_1hz(tsec(pos), np.where(np.isnan(pos_codes), -99, pos_codes), n1, 0, 4)
    sig["POSITION"] = pd.Series(sig["POSITION"]).ffill().to_numpy(np.float32)  # position has no 60-s limit

    ev = night.events()
    events = pd.DataFrame({
        "onset_s": (ev["start"] - t0).dt.total_seconds(),
        "duration_s": (ev["end"] - ev["start"]).dt.total_seconds(),
        "family": ev["family"], "type": ev["type"].astype(str),
        "value": pd.to_numeric(ev["value"], errors="coerce"), "origin": "final"})
    hy = night.hypnogram()
    hyp = _hyp_to_epochs(tsec(hy), hy["stage"].to_numpy())

    mk = night.markers()
    cp = mk[mk["marker"].astype(str).str.contains("cmH2O|CPAP|Bi-Level", case=False, regex=True)]
    cpap_onset = float((cp["time"].min() - t0).total_seconds()) if len(cp) else None
    if cpap_onset is None and night.has_cpap():
        pr = night.trend("Pressure")
        pr = pr[pr["value"] > 0]
        cpap_onset = float((pr["time"].min() - t0).total_seconds()) if len(pr) else None
    night.close()
    age = (t0 - r["dob"]).days / 365.25 if pd.notna(r["dob"]) else np.nan
    meta = {"rec_id": r["rec_id"], "subject_id": r["subject_id"], "cohort": "export", "montage": montage,
            "duration_s": dur, "t0_clock": t0.strftime("%H:%M:%S"), "sex": (info["sex"][:1] or "?").upper(),
            "age": round(age, 1) if np.isfinite(age) else None, "bmi": None,
            "cpap_onset_s": cpap_onset, "study_type": _study_type(cpap_onset, _first_sleep_s(hyp)),
            "report": {}, "diagnosis_codes": []}
    return meta, sig, events, hyp, None


def _domino_events(r: DominoRecording, t0: pd.Timestamp, source: str) -> pd.DataFrame:
    spec = [("FlowD", "flow", "respiratory", lambda c: FLOW_TYPES.get(c & 0xFF, "Body event" if c & 0xFF == 6 else
                                                                      "RERA" if c & 0xFF == 9 else f"flow_{c & 0xFF}")),
            ("Spo2", "SpO2_Analyse", "desaturation", lambda c: "Desaturation" if c == 0 else "Body Position Desaturation"),
            ("KorrelationMA", "MAK", "arousal", lambda c: AROUSAL_CODES.get(c & 0xFF, f"arousal_{c & 0xFF}")),
            ("PLM", "plm", "limb", lambda c: PLM_CODES.get(c & 0xFF, f"limb_{c & 0xFF}")),
            ("KardioUSA", "Kardio_Analyse", "cardiac", lambda c: CARDIAC_CODES.get(c & 0xFF, f"cardiac_{c & 0xFF}")),
            ("Snore", "snore", "snore", lambda c: "Snore")]
    if source == "auto":
        spec = spec[:2]
    frames = []
    for ana, base, fam, namer in spec:
        ev = r.events(ana, base, source=source)
        if not len(ev):
            continue
        frames.append(pd.DataFrame({
            "onset_s": (ev["start"] - t0).dt.total_seconds().to_numpy(),
            "duration_s": ev["duration_s"].to_numpy(), "family": fam,
            "type": [namer(int(c)) for c in ev["code"]], "value": ev["value"].astype(float).to_numpy(),
            "origin": ev["origin"].to_numpy()}))
    if not frames:
        return pd.DataFrame(columns=["onset_s", "duration_s", "family", "type", "value", "origin"])
    return pd.concat(frames, ignore_index=True).sort_values("onset_s").reset_index(drop=True)


def diagnosis_codes(text: str) -> list[str]:
    t = str(text or "").lower()
    codes = []
    if "obstructive sleep apnea" in t:
        m = re.search(r"obstructive sleep apnea syndrome[^|]*?(mild|moderate|severe)", t)
        codes.append(f"OSA_{m.group(1)}" if m else "OSA")
    if re.search(r"response|titration", t) and re.search(r"cmh2o|mbar|bipap|cpap", t):
        codes.append("PAP_titration")
    if "central" in t:
        codes.append("central_events")
    if "periodic limb movement" in t:
        codes.append("PLMD" if "r/o periodic" not in t else "PLMD_suspected")
    if "insomnia" in t:
        codes.append("insomnia")
    if "narcolepsy" in t:
        codes.append("narcolepsy")
    if "hypersomnia" in t:
        codes.append("hypersomnia")
    if "kleine" in t:
        codes.append("Kleine-Levin")
    if "hypoxemia" in t:
        codes.append("hypoxemia")
    if "epilep" in t:
        codes.append("epileptiform")
    if "asthma" in t or "overlap" in t:
        codes.append("overlap_asthma")
    if "anxiety" in t or "depress" in t or "psychiatr" in t:
        codes.append("psychiatric")
    return codes or (["none_reported"] if not t.strip() else ["other"])


def process_domino(r: dict) -> tuple:
    rec = DominoRecording(r["source"])
    hyp_final = rec.hypnogram("final")
    hyp_auto = rec.hypnogram("auto")
    t0 = rec.t0  # scoring-epoch boundary at/before the true recording start (.olm), like the EDF export
    frac = ((rec.recording_start or t0) - t0).total_seconds()
    # sampling rates differ between set-ups (EEG at 256 Hz or 128 Hz) -> infer each rate from the night length
    approx_dur = len(hyp_final) * config.EPOCH_S
    rate = lambda n: int(2 ** round(np.log2(n / approx_dur)))  # noqa: E731
    ref = next(p for n, p in rec.fes_files.items() if n in ("ECG II", "ECG 2", "C3", "C4", "F3", "E1"))
    n_ref = read_fes(ref)[1].n_samples
    fs_ref = rate(n_ref)
    cache: dict[str, tuple[np.ndarray, int]] = {}

    def ch(name: str):
        if name not in cache:
            x, hdr, _ = rec.read_channel(name)
            fs = rate(hdr.n_samples)
            off = frac + fes_start_delta(hdr.bytes_per_sample, fs)
            if name in EEG_EOG_RAW:
                x = -x
            cache[name] = (shift_start(x, fs, off), fs)
        return cache[name]

    sig = {}
    avail = rec.fes_files.keys()
    for canon, (a, b) in FES_DIFF.items():
        a, b = resolve_name(avail, a), resolve_name(avail, b)
        if a and b:
            (xa, fs), (xb, _) = ch(a), ch(b)
            m = min(len(xa), len(xb))
            sig[canon] = resample(xa[:m] - xb[:m], fs, TARGET_FS[canon])
    for name, (canon, sign) in FES_SIMPLE.items():
        name = resolve_name(avail, name)
        if name:
            x, fs = ch(name)
            if canon == "SNORE":
                sig["SNORE_ENV"] = envelope(x, fs, config.RESP_FS)
            else:
                sig[canon] = resample(sign * x, fs, TARGET_FS[canon])
    dur = n_ref / fs_ref + frac
    n1 = int(np.floor(dur))
    tsec = lambda df: (df["start"] - t0).dt.total_seconds().to_numpy()  # noqa: E731
    sp = read_anl(rec.adir / "Spo2" / "SpO2_Mittlere.anl")
    sp = sp[sp.code == 0]
    sig["SPO2"] = _trend_to_1hz(tsec(sp), sp["value"].to_numpy(), n1, 50, 100)
    # heart rate from our own R-peak detection (not DOMINO's KardioUSA analysis) - identical for new EDFs
    sig["HR"] = heart_rate_from_ecg(sig["ECG"], TARGET_FS["ECG"], n1) if "ECG" in sig else np.full(n1, np.nan, np.float32)
    lg = read_anl(rec.adir / "Koerperlage" / "lage.anl")
    lg = lg[lg.code == 0]
    pos = lg["value"].map(POS_DOMINO).fillna(-99).to_numpy()
    sig["POSITION"] = pd.Series(_trend_to_1hz(tsec(lg), pos, n1, 0, 4)).ffill().to_numpy(np.float32)

    events = _domino_events(rec, t0, "final")
    events_auto = _domino_events(rec, t0, "auto")
    hyp = _hyp_to_epochs(tsec(hyp_final), hyp_final["stage"].to_numpy())
    ha = _hyp_to_epochs(tsec(hyp_auto), hyp_auto["stage"].to_numpy()).rename(columns={"stage": "stage_auto"})
    hyp = hyp.merge(ha[["epoch", "stage_auto"]], on="epoch", how="left")

    cpap_onset = None
    for sub, fn in [("CPAPDruck", "Druck.anl"), ("BIPAPDruck", "Druck1.anl"), ("BIPAPDruck", "InspExsp.anl")]:
        p = rec.adir / sub / fn
        if p.exists():
            d = read_anl(p)
            d = d[d["value"] > 0]
            if len(d):
                t = float((d["start"].min() - t0).total_seconds())
                cpap_onset = t if cpap_onset is None else min(cpap_onset, t)
    e = rec.erg
    sex = str(e.get("PATIENTDATA_SEX", "?")).strip()[:1].upper() or "?"
    age = e.get("PATIENTDATA_AGE")
    bmi = e.get("PATIENTDATA_BMI")
    if pd.notna(r["dob"]):  # the birth date is more reliable than the typed age
        age = (t0 - r["dob"]).days / 365.25
    age = age if pd.notna(age) and 3 <= float(age) <= 100 else np.nan
    bmi = bmi if pd.notna(bmi) and 12 <= float(bmi) <= 70 else np.nan  # typing errors (e.g. 208) -> missing
    report = {v: e.get(k) for k, v in ERG_KEYS.items() if k in e}
    for k in ("ODI_SLEEP", "DESAT_SLEEP_INDEX", "SPO2_DESATURATION_SLEEP_INDEX"):
        if k in e:
            report["ODI"] = e[k]
            break
    diag_text = str(e.get("PATIENTDATA_DIAGNOSIS", ""))
    codes = diagnosis_codes(diag_text)
    meta = {"rec_id": r["rec_id"], "subject_id": r["subject_id"], "cohort": "domino", "montage": "DOMINO",
            "duration_s": dur, "t0_clock": t0.strftime("%H:%M:%S"), "sex": sex if sex in "MF" else "?",
            "age": round(float(age), 1) if pd.notna(age) else None,
            "bmi": round(float(bmi), 1) if pd.notna(bmi) and bmi else None,
            "cpap_onset_s": cpap_onset, "study_type": _study_type(cpap_onset, _first_sleep_s(hyp)),
            "report": report, "diagnosis_codes": codes, "has_report": bool(e),
            "duplicate_of": r.get("duplicate_of", "")}
    if "PAP_titration" in codes and meta["study_type"] == "diagnostic":
        meta["study_type"] = "titration"
    return meta, sig, events, hyp, events_auto


def run_one(r: dict, force: bool) -> dict:
    t = time.time()
    d = dataset.rec_dir(r["rec_id"])
    if (d / "meta.json").exists() and not force:
        meta = dataset.load_meta(r["rec_id"])
        return {"rec_id": r["rec_id"], "status": "cached", "meta": meta}
    try:
        meta, sig, events, hyp, events_auto = (process_export if r["cohort"] == "export" else process_domino)(r)
        dataset.save_recording(r["rec_id"], meta, sig, events, hyp, events_auto)
        return {"rec_id": r["rec_id"], "status": f"ok {time.time() - t:.0f}s", "meta": meta}
    except Exception as ex:  # keep going, report at the end
        return {"rec_id": r["rec_id"], "status": "error: " + repr(ex), "trace": traceback.format_exc()}


def summarise(key: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rec_id in key.rec_id:
        d = dataset.rec_dir(rec_id)
        if not (d / "meta.json").exists():
            continue
        meta = dataset.load_meta(rec_id)
        hyp = dataset.load_hypnogram(rec_id)
        ev = dataset.load_events(rec_id)
        slow, _, _ = dataset.load_signals(rec_id, "slow", mmap=False)
        row = {k: meta.get(k) for k in ("rec_id", "subject_id", "cohort", "montage", "study_type", "sex", "age", "bmi",
                                         "duration_s", "cpap_onset_s", "duplicate_of")}
        row["duration_h"] = round(meta["duration_s"] / 3600, 2)
        row["diagnosis_codes"] = ";".join(meta.get("diagnosis_codes", []))
        row["channels_missing"] = ";".join(sorted(set(sum((g["channels"] for g in meta["groups"].values()), [])) -
                                                  set(sum((g["present"] for g in meta["groups"].values()), []))))
        idx = dataset.clinical_indices(hyp, ev, slow, meta["duration_s"])
        row.update({f"calc_{k}": (round(v, 2) if isinstance(v, float) else v) for k, v in idx.items()})
        if meta.get("cpap_onset_s") is not None and meta["study_type"] == "split-night":
            diag = dataset.clinical_indices(hyp, ev, slow, meta["duration_s"], until_s=meta["cpap_onset_s"])
            row["calc_AHI_diagnostic_part"] = round(diag["AHI"], 2) if np.isfinite(diag["AHI"]) else np.nan
        row.update({f"report_{k}": v for k, v in meta.get("report", {}).items()})
        row["severity_calc"] = dataset.severity(row.get("calc_AHI", np.nan))
        rows.append(row)
    df = pd.DataFrame(rows)
    df["duplicate_of"] = df["duplicate_of"].fillna("")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    config.ensure_dirs()

    print("discovering recordings ...", flush=True)
    exp = discover_export()  # always discover both sources so that subject IDs stay stable
    dom = discover_domino()
    key = build_key(exp, dom)
    priv = key[["rec_id", "subject_id", "cohort", "duplicate_of", "name", "dob", "t0", "source"]]
    priv.to_csv(anonymize.KEY_FILE, index=False)
    print(f"{len(exp)} exported + {len(dom)} DOMINO nights, {key.subject_id.nunique()} subjects "
          f"(key written to PRIVATE_ROOT)", flush=True)

    todo = key.to_dict("records")
    if args.only:
        todo = [r for r in todo if r["rec_id"] in args.only]
    results = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run_one, r, args.force): r["rec_id"] for r in todo}
            for f in as_completed(futs):
                res = f.result()
                results.append(res)
                print(f"  {res['rec_id']}: {res['status']}", flush=True)
    else:
        for r in todo:
            res = run_one(r, args.force)
            results.append(res)
            print(f"  {res['rec_id']}: {res['status']}", flush=True)
    errs = [r for r in results if r["status"].startswith("error")]
    for r in errs:
        print("\n".join([f"--- {r['rec_id']}", r.get("trace", "")]))

    table = summarise(key)
    table.to_csv(config.DATASET_ROOT / "recordings.csv", index=False)
    (config.DATASET_ROOT / "BUILD_INFO.json").write_text(json.dumps({
        "built": pd.Timestamp.now().isoformat(timespec="seconds"), "n_recordings": int(len(table)),
        "n_subjects": int(table.subject_id.nunique()), "errors": [r["rec_id"] for r in errs]}, indent=1))
    print(f"recordings.csv: {len(table)} rows, errors: {len(errs)}")


if __name__ == "__main__":
    main()
