"""Readers for DOMINO *exports*: ``File > Export Raw Data`` (EDF) and
``File > Export Analysis Data > Data > Excel`` (XLSX, one sheet per analysis channel).

Sheet layout (all sheets): a small key/value header (``Signal ID``, ``Start Time``, ``Unit``,
``Signal Type``, optional ``Events list`` / ``Rate [s]``) followed by a table whose header row
starts with ``Time``:

* *Impuls* sheets (events):   ``Time start | Time end | Value | Event name``
* *Discret* sheets (states):  ``Time | Value``  (e.g. sleep profile, body position)
* *Analog* sheets (trends):   ``Time | Value``  (value-change samples, e.g. SpO2, heart rate)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pyedflib

# Sheet -> event family.  These are the scorer-approved results (the "answer key").
EVENT_SHEETS = {
    "Flow Events": "respiratory",
    "SpO2 Events": "desaturation",
    "Classification Arousals": "arousal",
    "PLM Events": "limb",
    "Snore Events": "snore",
    "Cardiac Events": "cardiac",
}
STAGE_MAP = {"Wake": "W", "N1": "N1", "N2": "N2", "N3": "N3", "REM": "R", "A": "A", "Artefact": "A"}


class ExportedNight:
    """One exported night: an EDF file plus the matching XLSX workbook."""

    def __init__(self, edf_path: Path, xlsx_path: Path | None = None):
        self.edf_path = Path(edf_path)
        self.xlsx_path = Path(xlsx_path) if xlsx_path is not None else None  # EDF-only use (inference)
        self._wb = None

    # ---- EDF ---------------------------------------------------------------------
    def edf_info(self) -> dict:
        with pyedflib.EdfReader(str(self.edf_path)) as f:
            h = f.getHeader()
            return {
                "start": pd.Timestamp(f.getStartdatetime()),
                "duration_s": float(f.file_duration),
                "labels": f.getSignalLabels(),
                "fs": [float(f.getSampleFrequency(i)) for i in range(f.signals_in_file)],
                "sex": (h.get("sex") or h.get("gender") or "").strip(),
                "birthdate": h.get("birthdate"),
                "annotations": list(zip(*f.readAnnotations())),
            }

    def read_edf_channels(self, labels: list[str]) -> dict[str, tuple[np.ndarray, float]]:
        """Physical-unit signals for the requested labels (missing labels are skipped)."""
        out = {}
        with pyedflib.EdfReader(str(self.edf_path)) as f:
            all_labels = f.getSignalLabels()
            for lab in labels:
                if lab in all_labels:
                    i = all_labels.index(lab)
                    out[lab] = (f.readSignal(i).astype(np.float32), float(f.getSampleFrequency(i)))
        return out

    # ---- XLSX --------------------------------------------------------------------
    @property
    def wb(self):
        if self._wb is None:
            self._wb = openpyxl.load_workbook(self.xlsx_path, read_only=True)
        return self._wb

    def close(self):
        if self._wb is not None:
            self._wb.close()
            self._wb = None

    def sheet_rows(self, sheet: str) -> list[tuple]:
        if sheet not in self.wb.sheetnames:
            return []
        rows = list(self.wb[sheet].iter_rows(values_only=True))
        head = [i for i, r in enumerate(rows) if r and isinstance(r[0], str) and r[0].startswith("Time")]
        return rows[head[0] + 1:] if head else []

    def events(self) -> pd.DataFrame:
        """All scored events as ``start, end, value, type, family`` (absolute timestamps)."""
        frames = []
        for sheet, family in EVENT_SHEETS.items():
            rows = [r for r in self.sheet_rows(sheet) if r and r[0] is not None and len(r) >= 4]
            if rows:
                df = pd.DataFrame([r[:4] for r in rows], columns=["start", "end", "value", "type"])
                df["family"] = family
                frames.append(df)
        if not frames:
            return pd.DataFrame(columns=["start", "end", "value", "type", "family"])
        ev = pd.concat(frames, ignore_index=True)
        ev["start"] = pd.to_datetime(ev["start"])
        ev["end"] = pd.to_datetime(ev["end"])
        return ev

    def discrete(self, sheet: str) -> pd.DataFrame:
        rows = [r[:2] for r in self.sheet_rows(sheet) if r and r[0] is not None]
        df = pd.DataFrame(rows, columns=["time", "value"])
        df["time"] = pd.to_datetime(df["time"])
        return df

    def hypnogram(self) -> pd.DataFrame:
        df = self.discrete("Sleep profile")
        df["stage"] = df["value"].map(STAGE_MAP).fillna("A")
        return df[["time", "stage"]]

    def trend(self, sheet: str) -> pd.DataFrame:
        """Analog trend; artefact markers ('A') become NaN."""
        df = self.discrete(sheet)
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        return df

    def markers(self) -> pd.DataFrame:
        if "Markers" not in self.wb.sheetnames:
            return pd.DataFrame(columns=["time", "marker"])
        rows = [r[:2] for r in list(self.wb["Markers"].iter_rows(values_only=True))[2:] if r and r[0] is not None]
        df = pd.DataFrame(rows, columns=["time", "marker"])
        df["time"] = pd.to_datetime(df["time"])
        return df

    def has_cpap(self) -> bool:
        return any(s in self.wb.sheetnames for s in ("Pressure", "P inspiration")) and bool(
            self.sheet_rows("Pressure") or self.sheet_rows("P inspiration")
        )
