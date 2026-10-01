"""Readers for the native SOMNOmedics DOMINO patient database.

The DOMINO software (SOMNOscreen plus PSG recorder) stores every night in a folder
``<patient>/<date>/<session>/`` containing

* ``<id>.erg``        - UTF-16 "KEY=type;unit;value" file with the clinical summary
                         (AHI, ODI, sleep architecture, demographics, free-text diagnosis).
* ``<name>.dt2``      - proprietary multiplexed raw recording (not needed, see ``Filter``).
* ``0/Filter/<k>.fes`` - one file per channel ``k`` (ids listed in ``0/etc/RAWCanal.cfg``).
* ``0/<Analysis>/*.anl|.add|.del`` - scored events: automatic result (``.anl``),
                         events added (``.add``) and deleted (``.del``) by the human scorer.

The formats below were reverse-engineered and validated against the official EDF/XLSX export
of the same night (recording P01): EEG/EOG/EMG/ECG match the EDF sample-for-sample (r = 1.000),
airflow/effort channels r >= 0.997, and all 139 scored respiratory events match to < 1 ms.
See ``data/README.md`` for the validation details.
"""
from __future__ import annotations

import datetime as dt
import re
import struct
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

OLE_EPOCH = dt.datetime(1899, 12, 30)
ANL_RECORD = 29  # bytes per record in .anl/.add/.del files
ANL_HEADER = 10  # "000000xx\r\n"
FES_HEADER = 26

# Stage codes used in SchlafProfil/profil.* ("Events list: N3,N2,N1,REM,Wake,Artefact").
STAGE_CODES = {0: "N3", 1: "N2", 2: "N1", 3: "R", 4: "W", 5: "A"}

# Airflow events (FlowD/flow.*). The low byte is the event type; the high byte (0x06) marks events
# created/edited by the human scorer. Mapping derived from the XLSX export and the .erg counts.
FLOW_TYPES = {
    1: "Hypopnea",
    2: "Obstructive Apnea",
    3: "Central Apnea",
    4: "Mixed Apnea",
}


# --------------------------------------------------------------------------------------
# low-level helpers
# --------------------------------------------------------------------------------------
def ole_to_datetime(x: float) -> dt.datetime:
    """Convert an OLE-automation date (days since 1899-12-30) to ``datetime``."""
    return OLE_EPOCH + dt.timedelta(days=float(x))


def read_utf16_ini(path: Path) -> dict[str, dict[str, str]]:
    """Parse the UTF-16 ``.cfg`` files (INI-like, duplicate-tolerant)."""
    text = Path(path).read_bytes().decode("utf-16", errors="replace")
    sections: dict[str, dict[str, str]] = {}
    cur = sections.setdefault("", {})
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("[") and line.endswith("]"):
            cur = sections.setdefault(line[1:-1], {})
        elif "=" in line:
            k, v = line.split("=", 1)
            cur[k.strip()] = v.strip()
    return sections


# --------------------------------------------------------------------------------------
# .erg - clinical summary
# --------------------------------------------------------------------------------------
_TIME_RE = re.compile(r"^(\d+):(\d{2}):(\d{2})$")


def _parse_erg_value(type_code: str, value: str):
    """Types: 0 text, 1 int, 2 float, 3 duration (hh:mm:ss -> minutes), 4 date, 5 datetime."""
    value = value.strip()
    try:
        if type_code in ("1", "2"):
            return float(value) if value else np.nan
        if type_code == "3":
            m = _TIME_RE.match(value)
            return int(m.group(1)) * 60 + int(m.group(2)) + int(m.group(3)) / 60 if m else np.nan
    except ValueError:
        return np.nan
    return value


def read_erg(path: Path) -> dict[str, object]:
    """Read a ``.erg`` results file into ``{KEY: value}`` (numbers parsed, durations in minutes)."""
    text = Path(path).read_bytes().decode("utf-16", errors="replace")
    out: dict[str, object] = {}
    for line in text.splitlines():
        if "=" not in line or line.startswith("["):
            continue
        key, rest = line.split("=", 1)
        parts = rest.split(";", 2)
        if len(parts) == 3:
            out[key.strip()] = _parse_erg_value(parts[0], parts[2])
        else:
            out[key.strip()] = rest.strip()
    return out


# --------------------------------------------------------------------------------------
# .anl / .add / .del - scored events and trends
# --------------------------------------------------------------------------------------
def _empty_anl() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "start": pd.Series([], dtype="datetime64[ns]"),
            "duration_s": pd.Series([], dtype="float64"),
            "code": pd.Series([], dtype="int64"),
            "value": pd.Series([], dtype="int64"),
            "flag_bits": pd.Series([], dtype="int64"),
        }
    )


def read_anl(path: Path) -> pd.DataFrame:
    """Read a DOMINO analysis file.

    Each 29-byte record = start (OLE double) | duration (days, double) | 4 flag bytes |
    int32 code | int32 value | 1 byte.  Header ``000000xx`` gives the file kind
    (65 = event list, 66/68 = continuous trend, 67 = discrete states).
    """
    path = Path(path)
    if not path.exists() or path.stat().st_size < ANL_HEADER + ANL_RECORD:
        return _empty_anl()
    raw = path.read_bytes()
    body = raw[ANL_HEADER:]
    n = len(body) // ANL_RECORD
    rec = np.frombuffer(body[: n * ANL_RECORD], dtype=np.uint8).reshape(n, ANL_RECORD)
    start = rec[:, 0:8].copy().view("<f8").ravel()
    dur = rec[:, 8:16].copy().view("<f8").ravel()
    flags = rec[:, 16:20].copy().view("<u4").ravel()
    code = rec[:, 20:24].copy().view("<i4").ravel()
    value = rec[:, 24:28].copy().view("<i4").ravel()
    ok = np.isfinite(start) & (start > 30000) & (start < 60000) & np.isfinite(dur) & (np.abs(dur) < 10)
    start, dur, flags, code, value = start[ok], dur[ok], flags[ok], code[ok], value[ok]
    df = pd.DataFrame(
        {
            "start": pd.to_datetime(OLE_EPOCH) + pd.to_timedelta(start, unit="D"),
            "duration_s": dur * 86400.0,
            "code": code.astype(np.int64),
            "value": value.astype(np.int64),
            "flag_bits": flags.astype(np.int64),
        }
    )
    return df


def _event_key(df: pd.DataFrame) -> list[tuple[int, int, int]]:
    """(start in ms, duration in ms, code) - identifies one stored event version."""
    t = (df["start"].astype("int64") // 1_000_000).to_numpy()
    d = np.round(df["duration_s"].to_numpy() * 1000).astype(np.int64)
    return list(zip(t.tolist(), d.tolist(), df["code"].tolist()))


def final_events(folder: Path, base: str, min_overlap: float = 0.3) -> pd.DataFrame:
    """Scorer-approved events = automatic (``.anl``) - deleted (``.del``) + added (``.add``).

    ``.add``/``.del`` behave like an edit log: a moved event appears as "delete old version,
    add new version", and intermediate versions may only exist in ``.del``.  Deletions are
    therefore applied in two passes:

    1. exact one-to-one match on (start, duration, code);
    2. a deletion that matched nothing removes the *automatic* event of the same code that
       overlaps it most (overlap / shorter duration >= ``min_overlap``).

    Validated on P01: 139/139 exported events recovered (see ``data/README.md``).
    """
    folder = Path(folder)
    auto = read_anl(folder / f"{base}.anl").assign(origin="auto")
    added = read_anl(folder / f"{base}.add").assign(origin="manual")
    deleted = read_anl(folder / f"{base}.del")
    parts = [d for d in (auto, added) if len(d)]
    ev = pd.concat(parts, ignore_index=True) if parts else _empty_anl().assign(origin=pd.Series([], dtype=object))
    if not len(ev) or not len(deleted):
        return ev.sort_values("start").reset_index(drop=True) if len(ev) else ev

    keep = np.ones(len(ev), dtype=bool)
    pending: dict[tuple, int] = {}
    for k in _event_key(deleted):
        pending[k] = pending.get(k, 0) + 1
    for i, k in enumerate(_event_key(ev)):  # pass 1: exact matches
        if pending.get(k, 0) > 0:
            pending[k] -= 1
            keep[i] = False

    s = ev["start"].astype("int64").to_numpy() / 1e9
    e = s + ev["duration_s"].to_numpy()
    code = ev["code"].to_numpy()
    is_auto = (ev["origin"] == "auto").to_numpy()
    for (t_ms, d_ms, c), n_left in pending.items():  # pass 2: moved/resized automatic events
        for _ in range(n_left):
            ds, de = t_ms / 1000.0, t_ms / 1000.0 + d_ms / 1000.0
            ov = np.minimum(e, de) - np.maximum(s, ds)
            shorter = np.maximum(np.minimum(e - s, de - ds), 1e-6)
            score = np.where(keep & is_auto & (code == c) & (ov > 0), ov / shorter, 0.0)
            j = int(np.argmax(score))
            if score[j] >= min_overlap:
                keep[j] = False
    return ev[keep].sort_values("start").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# .fes - per-channel signal files
# --------------------------------------------------------------------------------------
_IMA_STEP = np.array(
    [7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88,
     97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658,
     724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660,
     4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818,
     18500, 20350, 22385, 24623, 27086, 29794, 32767], dtype=np.int64)
_IMA_INDEX = np.array([-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8], dtype=np.int64)


def _ima_adpcm_py(nibbles: np.ndarray) -> np.ndarray:
    pred, idx = 0, 0
    steps, adj = _IMA_STEP.tolist(), _IMA_INDEX.tolist()
    out = np.empty(len(nibbles), dtype=np.float32)
    for i, n in enumerate(nibbles.tolist()):
        step = steps[idx]
        diff = step >> 3
        if n & 4:
            diff += step
        if n & 2:
            diff += step >> 1
        if n & 1:
            diff += step >> 2
        pred = pred - diff if n & 8 else pred + diff
        pred = 32767 if pred > 32767 else (-32768 if pred < -32768 else pred)
        idx += adj[n]
        idx = 0 if idx < 0 else (88 if idx > 88 else idx)
        out[i] = pred
    return out


try:  # numba makes the decoder ~50x faster; fall back to pure Python otherwise
    from numba import njit

    @njit(cache=True)
    def _ima_adpcm_nb(nibbles, steps, adj):  # pragma: no cover - compiled
        pred = 0
        idx = 0
        out = np.empty(nibbles.shape[0], dtype=np.float32)
        for i in range(nibbles.shape[0]):
            n = nibbles[i]
            step = steps[idx]
            diff = step >> 3
            if n & 4:
                diff += step
            if n & 2:
                diff += step >> 1
            if n & 1:
                diff += step >> 2
            if n & 8:
                pred -= diff
            else:
                pred += diff
            if pred > 32767:
                pred = 32767
            elif pred < -32768:
                pred = -32768
            idx += adj[n]
            if idx < 0:
                idx = 0
            elif idx > 88:
                idx = 88
            out[i] = pred
        return out

    def ima_adpcm_decode(nibbles: np.ndarray) -> np.ndarray:
        return _ima_adpcm_nb(nibbles.astype(np.int64), _IMA_STEP, _IMA_INDEX)
except Exception:  # pragma: no cover
    ima_adpcm_decode = _ima_adpcm_py


@dataclass
class FesHeader:
    hp_hz: float
    lp_raw: int
    notch_raw: int
    n_samples: int
    bytes_per_sample: int  # 2 = int16 PCM, 1 = 4-bit IMA-ADPCM (two samples per byte)


def read_fes(path: Path) -> tuple[np.ndarray, FesHeader]:
    """Return the channel in 16-bit digital units (float32) plus its header."""
    raw = Path(path).read_bytes()
    h = struct.unpack("<13H", raw[:FES_HEADER])
    n = struct.unpack("<I", raw[14:18])[0]
    hdr = FesHeader(hp_hz=h[1] / 100, lp_raw=h[2], notch_raw=h[3], n_samples=n, bytes_per_sample=h[12])
    body = np.frombuffer(raw[FES_HEADER:], dtype=np.uint8)
    if hdr.bytes_per_sample == 1:
        nib = np.empty(2 * len(body), dtype=np.int64)
        nib[0::2] = body >> 4
        nib[1::2] = body & 15
        x = ima_adpcm_decode(nib)
    else:
        x = np.frombuffer(body[: len(body) // 2 * 2].tobytes(), dtype="<i2").astype(np.float32)
    return x[:n], hdr


# --------------------------------------------------------------------------------------
# one recording
# --------------------------------------------------------------------------------------
# DOMINO channel name -> (canonical name, sign).  Referenced EEG/EOG are computed as differences.
FES_SIMPLE = {
    "ECG II": ("ECG", 1),
    "PLM l": ("LEG_L", 1),
    "PLM r": ("LEG_R", 1),
    "Pressure Flow": ("FLOW_PRESSURE", -1),  # the EDF export inverts nasal pressure
    "Flow Th.": ("FLOW_THERM", 1),
    "Thorax": ("THORAX", 1),
    "RIP Thorax": ("RIP_THORAX", 1),
    "RIP Abdomen": ("RIP_ABDOMEN", 1),
    "Pressure Snore": ("SNORE", 1),
}
FES_DIFF = {  # canonical = a - b (AASM recommended derivations)
    "F4-M1": ("F4", "M1"), "C4-M1": ("C4", "M1"), "O2-M1": ("O2", "M1"),
    "F3-M2": ("F3", "M2"), "C3-M2": ("C3", "M2"), "O1-M2": ("O1", "M2"),
    "E1-M2": ("E1", "M2"), "E2-M1": ("E2", "M1"), "CHIN": ("EMG1", "EMG2"),
}
# Older recordings use a different naming for the same electrodes (A1/A2 = M1/M2 mastoids, etc.).
FES_ALIASES = {"M1": ["M1", "A1"], "M2": ["M2", "A2"], "E1": ["E1", "EOG1"], "E2": ["E2", "EOG2"],
               "EMG1": ["EMG1", "EMG+"], "EMG2": ["EMG2", "EMG-"], "ECG II": ["ECG II", "ECG 2"],
               "PLM l": ["PLM l", "PLMl"], "PLM r": ["PLM r", "PLMr"]}


def resolve_name(available, name: str) -> str | None:
    """First alias of ``name`` present in ``available`` (channel names of one recording)."""
    for alias in FES_ALIASES.get(name, [name]):
        if alias in available:
            return alias
    return None


# Start of the first .fes sample relative to the recording start written in the .olm file, by storage
# type.  Measured on night P01 (available both as EDF export and as native DOMINO files); with these
# offsets the decoded signals match the EDF export sample-for-sample.
FES_DELTA_PCM_S = -0.015625       # int16 channels (EEG/EOG/EMG/ECG/legs/snore)
FES_DELTA_ADPCM_SLOW_S = -0.25     # 4-bit ADPCM channels at <= 32 Hz (effort belts, thermistor)
FES_DELTA_ADPCM_FAST_S = -0.0390625  # 4-bit ADPCM channels at 256 Hz (nasal pressure)


def fes_start_delta(bytes_per_sample: int, fs: int) -> float:
    if bytes_per_sample == 2:
        return FES_DELTA_PCM_S
    return FES_DELTA_ADPCM_SLOW_S if fs <= 32 else FES_DELTA_ADPCM_FAST_S


class DominoRecording:
    """Lazy accessor for one DOMINO night folder ``<patient>/<date>/<session>``."""

    def __init__(self, rec_dir: Path):
        self.rec_dir = Path(rec_dir)
        self.adir = self.rec_dir / "0"

    # ---- metadata ---------------------------------------------------------------
    @cached_property
    def erg(self) -> dict:
        files = sorted(self.rec_dir.glob("*.erg"))
        return read_erg(files[0]) if files else {}

    @cached_property
    def erg_auto(self) -> dict:
        p = self.adir / "scorer" / "auto" / "Results.erg"
        return read_erg(p) if p.exists() else {}

    @cached_property
    def raw_config(self) -> dict[str, dict[str, str]]:
        p = self.adir / "etc" / "RAWCanal.cfg"
        return read_utf16_ini(p) if p.exists() else {}

    @cached_property
    def channel_names(self) -> dict[int, str]:
        return {int(k): v for k, v in self.raw_config.get("ChannelNames", {}).items()}

    @cached_property
    def calibration(self) -> dict[int, tuple[float, float, str]]:
        """channel id -> (physical min, physical max, unit)."""
        out = {}
        for k, v in self.raw_config.get("Calibration", {}).items():
            parts = v.split()
            if len(parts) >= 3:
                lo = struct.unpack("<i", struct.pack("<I", int(parts[0], 16)))[0]
                hi = struct.unpack("<i", struct.pack("<I", int(parts[1], 16)))[0]
                out[int(k)] = (float(lo), float(hi), parts[2].strip("[]"))
        return out

    @cached_property
    def fes_files(self) -> dict[str, Path]:
        names = self.channel_names
        return {names.get(int(p.stem), p.stem): p for p in (self.adir / "Filter").glob("*.fes") if p.stem.isdigit()}

    @cached_property
    def recording_start(self) -> pd.Timestamp | None:
        """True start of the signal data: first "start" (type 1) record of the ``.olm`` marker file.

        The hypnogram's first epoch starts 1-60 s *earlier* (DOMINO aligns epochs to the analysis
        start), so the hypnogram must not be used as the signal time base.  The ``0``/``1`` pairs later
        in the file are markers, not gaps: the .fes length always equals start -> end.
        """
        files = sorted(self.rec_dir.glob("*.olm"))
        if not files:
            return None
        for line in files[0].read_text(encoding="latin-1").splitlines():
            parts = line.split(";")
            if len(parts) >= 3 and parts[0] == "1":
                return pd.Timestamp(ole_to_datetime(float(parts[1])))
        return None

    @cached_property
    def t0(self) -> pd.Timestamp:
        """Time zero of the night = the scoring-epoch boundary at or just before the recording start.

        This is exactly what DOMINO's EDF export does (P01: data from 00:34:30.75, epochs from 00:34:00,
        EDF starts 00:34:30), so the 30-s grid of our dataset coincides with the scorer's epochs.
        """
        hyp = read_anl(self.adir / "SchlafProfil" / "profil.anl")
        grid0 = hyp["start"].iloc[0] if len(hyp) else None
        start = self.recording_start
        if grid0 is None:
            return (start or pd.Timestamp(dt.datetime.strptime(
                str(self.erg["PATIENTDATA_RECFROM"]).split(",")[0], "%d.%m.%Y %H:%M:%S"))).floor("s")
        if start is None:
            return grid0
        k = np.floor((start - grid0).total_seconds() / 30.0 + 1e-6)
        return grid0 + pd.Timedelta(seconds=30 * k)

    # ---- signals ----------------------------------------------------------------
    def read_channel(self, name: str) -> tuple[np.ndarray, float, float]:
        """Physical-unit signal, sampling rate and start offset (s) of one DOMINO channel."""
        path = self.fes_files[name]
        x, hdr = read_fes(path)
        ids = {v: k for k, v in self.channel_names.items()}
        lo, hi, _unit = self.calibration.get(ids.get(name, -1), (-32768.0, 32767.0, ""))
        x = x * np.float32((hi - lo) / 65536.0)
        return x, hdr, path

    def duration_s(self) -> float:
        n = max(read_fes(p)[1].n_samples for p in list(self.fes_files.values())[:1])
        return n / 256.0

    @staticmethod
    def infer_fs(n_samples: int, n_ref_256: int) -> int:
        fs = 256.0 * n_samples / n_ref_256
        return int(2 ** round(np.log2(fs)))

    # ---- scoring ----------------------------------------------------------------
    def hypnogram(self, source: str = "final") -> pd.DataFrame:
        """30-s stages.

        ``auto``  = DOMINO automatic staging (``profil.anl``).
        ``final`` = automatic staging overwritten by every epoch the scorer edited (``profil.add``).
        On most diagnostic nights the scorer re-scored the whole night, but on many titration nights
        only part of it, so the manual file alone is not a complete hypnogram.
        """
        d = self.adir / "SchlafProfil"
        auto = read_anl(d / "profil.anl")
        auto = auto[auto["code"] == 0] if len(auto) else auto  # a code of 2**30 marks the list terminator
        df = auto
        if source == "final":
            man = read_anl(d / "profil.add")
            man = man[man["code"] == 0] if len(man) else man
            if len(man) and len(auto):
                key = lambda s: s.dt.round("1s")  # noqa: E731
                merged = pd.concat([auto.assign(k=key(auto["start"])), man.assign(k=key(man["start"]))])
                df = merged.drop_duplicates("k", keep="last").sort_values("start")
            elif len(man):
                df = man
        if not len(df):
            return pd.DataFrame({"start": pd.to_datetime([]), "stage": []})
        df = df.copy()
        df["stage"] = df["value"].map(STAGE_CODES).fillna("A")
        return df[["start", "stage"]].reset_index(drop=True)

    def events(self, analysis: str, base: str, source: str = "final") -> pd.DataFrame:
        folder = self.adir / analysis
        if source == "auto":
            return read_anl(folder / f"{base}.anl").assign(origin="auto")
        return final_events(folder, base)

    def trend(self, analysis: str, base: str) -> pd.DataFrame:
        """Continuous trend stored as value-change samples (e.g. SpO2_Mittlere, PR_Kurve)."""
        return read_anl(self.adir / analysis / f"{base}.anl")[["start", "value"]]
