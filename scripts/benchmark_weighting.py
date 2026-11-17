"""Paired nested subject CV; aggregate output only, no patient-level files.

This is a development experiment on the existing cohort, not a new locked test.
Scored sleep is held fixed to isolate event-count model changes.
"""
import sys
import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sleeplab import config, dataset, models, evaluate


def provenance():
    """Hashes identify inputs without exporting any patient rows or identifiers."""
    root = Path(__file__).resolve().parents[1]
    files = {"epoch_features": config.CACHE_ROOT / "epoch_features.parquet",
             "recordings": config.DATASET_ROOT / "recordings.csv",
             "label_audit": config.DATASET_ROOT / "label_audit.csv",
             "benchmark": Path(__file__),
             **{name: root / "src/sleeplab" / (name + ".py") for name in ["models", "evaluate", "dataset"]}}
    return {"sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()},
            "versions": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "lightgbm", "scikit-learn"]},
            "outer_seed": 0, "inner_seeds": list(range(100,105)), "bootstrap_seed": 17}


def fit(d, cols, power):
    size = d.groupby("subject_id").subject_id.transform("size").to_numpy()
    weights = size.astype(float) ** (-power)
    weights /= weights.mean()
    return models.poisson_model().set_params(n_jobs=4).fit(d[cols], d.n_ah_start, sample_weight=weights)


def nightly(d, pred):
    g = d.assign(pred=pred).groupby("rec_id")
    return g.pred.sum() / (g.size() / 120)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "Mehrshad/results/11_weighting_experiment.json")
    args = parser.parse_args()
    started = time.time()
    rec = dataset.recordings(reviewed_only=True)
    f = pd.read_parquet(config.CACHE_ROOT / "epoch_features.parquet")
    f = f[f.rec_id.isin(rec.rec_id)]
    d = models.apnea_epochs(f, rec)
    cols = models.feature_columns(d)
    ref = rec.set_index("rec_id").calc_AHI
    subjects = rec.set_index("rec_id").subject_id
    powers = [0., 0.5, 1.]
    parts, choices = [], []
    folds = evaluate.subject_folds(d.subject_id.to_numpy(), 5, 0)
    for k, (tr, te) in enumerate(folds):
        train, test = d.iloc[tr].reset_index(drop=True), d.iloc[te]
        assert not set(train.subject_id) & set(test.subject_id)
        inner_folds = evaluate.subject_folds(train.subject_id.to_numpy(), 4, 100+k)
        predictions, scores = {}, {}
        for power in powers:
            inner = np.zeros(len(train))
            for a, b in inner_folds:
                m = fit(train.iloc[a], cols, power)
                inner[b] = m.predict(train.iloc[b][cols])
            oof = nightly(train, inner)
            y = ref.reindex(oof.index).to_numpy()
            # Selection uses raw held-out counts, never outer-test outcomes.
            scores[power] = float(np.mean(np.abs(oof.to_numpy()-y)))
            cal = models.fit_ahi_calibration(oof.to_numpy(), y)
            raw = nightly(test, fit(train, cols, power).predict(test[cols]))
            predictions[power] = pd.Series(models.apply_ahi_calibration(raw.to_numpy(), cal), index=raw.index)
            print(f'fold {k+1}/5 power {power}: inner MAE {scores[power]:.3f}; elapsed {time.time()-started:.0f}s', flush=True)
        selected = min(powers, key=scores.get)
        out = pd.DataFrame({f'weight_{p}': predictions[p] for p in powers})
        out['selected'] = predictions[selected]
        out['ref'] = ref.reindex(out.index)
        out['subject'] = subjects.reindex(out.index)
        parts.append(out)
        choices.append({'fold': k, 'selected_power': selected, 'inner_raw_mae': scores})
    all_ = pd.concat(parts)
    metrics = {c: evaluate.ahi_agreement(all_.ref.to_numpy(), all_[c].to_numpy())
               for c in ['weight_0.0','weight_0.5','weight_1.0','selected']}
    delta = lambda x: float((x.selected-x.ref).abs().mean()-(x['weight_0.0']-x.ref).abs().mean())
    ci = evaluate.cluster_bootstrap(all_, 'subject', delta, n_boot=2000, seed=17)
    result = {'scope':'Development cohort; scored sleep; paired nested 5-fold subject CV',
              'nights':len(all_), 'people':all_.subject.nunique(), 'epochs':len(d),
              'metrics':metrics, 'selection':choices, 'selected_minus_baseline_MAE_95CI':ci,
              'seconds':time.time()-started, 'provenance':provenance()}
    path = args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2),encoding='utf-8')
    print(json.dumps(result, indent=2),flush=True)


if __name__ == '__main__':
    main()
