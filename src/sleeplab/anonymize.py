"""Pseudonymisation helpers.

Patients are only ever referred to by IDs:

* ``Sxxx`` - subject (person).  One person can have several nights (diagnostic + CPAP titration).
* ``Pxx``  - exported night (EDF + XLSX), numbered like the folders ``1..25`` of the export.
* ``Dxxx`` - night decoded from the native DOMINO database.

The only file that links IDs to identities is ``PRIVATE_ROOT/id_key.csv``; it is written by
``scripts/build_dataset.py`` and must never leave the local machine.  ``scan_for_identifiers``
checks any folder (e.g. the git repository) for leaked name tokens without printing them.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

from .config import PRIVATE_ROOT

KEY_FILE = PRIVATE_ROOT / "id_key.csv"
_COMMON = {"zadeh", "manesh", "sayyedeh", "seyed", "mohammad", "ali", "reza", "amir", "hossein", "hosein", "fatemeh", "zahra", "mahdi", "saeed"}


def name_tokens(name: str) -> set[str]:
    """Lower-case alphabetic tokens of a person name (dates/digits/punctuation removed)."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = re.sub(r"[^A-Za-z]+", " ", s).lower()
    return {t for t in s.split() if len(t) >= 3}


def same_person(a: str, b: str) -> bool:
    """Loose name match that tolerates transliteration variants (split or joined surname parts, extra given names)."""
    ta, tb = name_tokens(a), name_tokens(b)
    if not ta or not tb:
        return False
    ja, jb = "".join(sorted(ta)), "".join(sorted(tb))
    if ta == tb or ja == jb:
        return True
    inter = ta & tb
    distinctive = inter - _COMMON
    return len(inter) >= 2 and bool(distinctive) or (len(distinctive) >= 1 and len(inter) / len(ta | tb) >= 0.5)


def load_key() -> pd.DataFrame:
    return pd.read_csv(KEY_FILE)


def scan_for_identifiers(folder: Path, extra_tokens: set[str] | None = None,
                         skip_suffixes=(".png", ".jpg", ".jpeg", ".pdf", ".npz", ".npy", ".joblib", ".pt",
                                        ".keras", ".parquet", ".pkl")) -> dict[str, int]:
    """Count occurrences of private name tokens in text files below ``folder``.

    Returns ``{relative_path: n_hits}`` only - never the matched names themselves.
    Base64-encoded images inside notebooks are ignored.
    """
    key = load_key()
    tokens: set[str] = set(extra_tokens or ())
    for n in key.get("name", pd.Series(dtype=str)).dropna():
        tokens |= {t for t in name_tokens(n) if len(t) >= 4} - _COMMON
    if not tokens:
        return {}
    pat = re.compile(r"(?<![A-Za-z])(" + "|".join(sorted(map(re.escape, tokens))) + r")(?![A-Za-z])", re.I)
    hits: dict[str, int] = {}
    for p in Path(folder).rglob("*"):
        if not p.is_file() or ".git" in p.parts or p.suffix.lower() in skip_suffixes:
            continue
        raw = p.read_bytes()
        text = None
        for enc in ("utf-8", "utf-16"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            text = raw.decode("latin-1")
        text = re.sub(r'"image/(png|jpeg|svg\+xml)": "[^"]*"', "", text)
        text = re.sub(r"[A-Za-z0-9+/=]{200,}", "", text)
        n = len(pat.findall(text))
        if n:
            hits[str(p.relative_to(folder))] = n
    return hits
