"""Find nights whose scoring was never reviewed by a technician and write ``DATASET_ROOT/label_audit.csv``.

    python scripts/audit_labels.py

DOMINO keeps its automatic analysis next to the final (technician) scoring. In a reviewed night the
technicians change about a third of the stages and delete/re-score almost all automatic respiratory
markers; in an unreviewed night the "final" scoring *is* the automatic analysis (hypnogram identical to the
automatic one, no respiratory marker deleted or edited). Such labels are not technician labels and must not
be used to train or evaluate models. Exported nights have no automatic copy; for them the fingerprint of an
unreviewed analysis is used (no REM + mostly fixed 10-s automatic RERA markers), validated here on the
DOMINO nights where the truth is known. See ``data/06_label_audit.ipynb``.

Writes IDs and numbers only.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd  # noqa: E402

from sleeplab import config, dataset  # noqa: E402


def main() -> None:
    rec = pd.read_csv(config.DATASET_ROOT / "recordings.csv")
    a = dataset.label_audit(rec.rec_id)
    a = a.merge(rec[["rec_id", "cohort", "study_type"]], on="rec_id")
    dom = a[a.review_evidence.str.startswith("DOMINO")]
    tp = int((~dom.labels_reviewed & dom.fingerprint_unreviewed).sum())
    fn = int((~dom.labels_reviewed & ~dom.fingerprint_unreviewed).sum())
    fp = int((dom.labels_reviewed & dom.fingerprint_unreviewed).sum())
    print(f"DOMINO nights: {len(dom)}, unreviewed by direct evidence: {(~dom.labels_reviewed).sum()}")
    print(f"fingerprint vs direct evidence on DOMINO nights: TP {tp}, FN {fn}, FP {fp}")
    exp = a[~a.review_evidence.str.startswith("DOMINO")]
    print(f"exported nights: {len(exp)}, unreviewed by fingerprint: {(~exp.labels_reviewed).sum()} "
          f"({', '.join(exp.loc[~exp.labels_reviewed, 'rec_id'])})")
    print("unreviewed nights by study type:", a.loc[~a.labels_reviewed].groupby("study_type").size().to_dict())
    a.to_csv(config.DATASET_ROOT / "label_audit.csv", index=False)
    print(f"-> {config.DATASET_ROOT / 'label_audit.csv'}")


if __name__ == "__main__":
    main()
