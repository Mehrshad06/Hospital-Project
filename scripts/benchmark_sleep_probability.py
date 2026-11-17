"""Compare hard vs probabilistic sleep aggregation with aligned subject folds.

Development-cohort experiment, not a new independent test. Only scored epochs
of diagnostic nights are evaluated, as in notebook 05. The two fixed rules share
event predictions and a calibration fitted on training-only scored-sleep OOF AHI.
No existing OOF staging cache or fitted final model is reused.
Only aggregate results are written.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd


def aggregate(frame, counts, sleep_weight):
    if len(frame) != len(counts) or len(frame) != len(sleep_weight):
        raise ValueError("Epoch inputs do not align")
    w = np.asarray(sleep_weight, float)
    if not np.isfinite(w).all() or ((w < 0) | (w > 1)).any():
        raise ValueError("Sleep weights must be finite probabilities")
    d = frame[["rec_id"]].assign(count=np.asarray(counts)*w, weight=w)
    g = d.groupby("rec_id").sum()
    return (120*g["count"]/g.weight.where(g.weight > 0)), g.weight/2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo/"src"))
    from sleeplab import config, dataset, evaluate, inference, models
    start = time.time()
    rec = dataset.recordings(reviewed_only=True)
    f = pd.read_parquet(config.CACHE_ROOT/"epoch_features.parquet")
    f = f[f.rec_id.isin(rec.rec_id)].reset_index(drop=True)
    yp = pd.read_parquet(config.CACHE_ROOT/"yasa_probs.parquet")
    if yp.duplicated(["rec_id", "epoch"]).any():
        raise ValueError("Duplicate YASA epochs")
    s = inference.staging_table(f[f.stage.isin(inference.STAGES)].copy(), yp, group="rec_id")
    scols = inference.staging_columns(s)
    if s.filter(regex="^yasa_[WN R]").isna().all(axis=1).any():
        raise ValueError("Missing YASA probabilities")
    d = models.apnea_epochs(f, rec)
    acols = models.feature_columns(d)
    diag = set(rec.loc[rec.study_type.eq("diagnostic"), "rec_id"])
    a = s[s.rec_id.isin(diag) & ~s.on_cpap].reset_index(drop=True)
    ref = rec.set_index("rec_id").calc_AHI
    people = rec.set_index("rec_id").subject_id
    parts = []
    for k, (tr, te) in enumerate(evaluate.subject_folds(a.subject_id.to_numpy(), 5, 0)):
        test = a.iloc[te]
        held = set(test.subject_id)
        train = d[~d.subject_id.isin(held)].reset_index(drop=True)
        st_train = s[~s.subject_id.isin(held)]
        assert not held & set(train.subject_id)
        assert not held & set(st_train.subject_id)
        # Include titration nights for staging, but exclude EVERY night of held-out people.
        stager = lgb.LGBMClassifier(n_estimators=500, learning_rate=.05, num_leaves=63,
            min_child_samples=50, subsample=.8, subsample_freq=1, colsample_bytree=.6,
            class_weight="balanced", verbose=-1, n_jobs=4)
        y = st_train.stage.map({v:i for i,v in enumerate(inference.STAGES)})
        stager.fit(st_train[scols], y)
        p = stager.predict_proba(test[scols])
        if not np.array_equal(stager.classes_, np.arange(5)):
            raise ValueError("Stage classes incomplete")
        print(f'fold {k+1}/5: stager fitted, {time.time()-start:.0f}s', flush=True)
        counts = models.poisson_model().set_params(n_jobs=4).fit(train[acols], train.n_ah_start).predict(test[acols])
        inner = np.zeros(len(train))
        for it, iv in evaluate.subject_folds(train.subject_id.to_numpy(), 4, 100+k):
            m = models.poisson_model().set_params(n_jobs=4)
            m.fit(train.iloc[it][acols], train.n_ah_start.iloc[it])
            inner[iv] = m.predict(train.iloc[iv][acols])
        oof, _ = aggregate(train, inner, np.ones(len(train)))
        cal = models.fit_ahi_calibration(oof.to_numpy(), ref.reindex(oof.index).to_numpy())
        out = pd.DataFrame(index=sorted(test.rec_id.unique()))
        out['ref'] = ref.reindex(out.index)
        out['subject'] = people.reindex(out.index)
        out['tst_ref'] = test.groupby('rec_id').is_sleep.sum()/2
        for tag, w in [('hard', p.argmax(1) != 0), ('soft', 1-p[:,0])]:
            raw, tst = aggregate(test, counts, w)
            out[tag] = pd.Series(models.apply_ahi_calibration(raw.to_numpy(), cal), index=raw.index)
            out[tag+'_tst'] = tst
        parts.append(out)
        print(f'fold {k+1}/5 complete, {time.time()-start:.0f}s', flush=True)
    n = pd.concat(parts)
    common = n[np.isfinite(n[['ref','hard','soft']]).all(axis=1)]
    metrics = {}
    for tag in ['hard','soft']:
        metrics[tag] = evaluate.ahi_agreement(common.ref.to_numpy(), common[tag].to_numpy())
        metrics[tag]['tst_MAE_minutes'] = float((common[tag+'_tst']-common.tst_ref).abs().mean())
        for threshold in [5,15,30]:
            yt = common.ref.to_numpy() >= threshold
            pred = common[tag].to_numpy() >= threshold
            metrics[tag][f'sensitivity_ge{threshold}'] = float(pred[yt].mean())
            metrics[tag][f'specificity_ge{threshold}'] = float((~pred[~yt]).mean())
    diff = lambda x: float((x.soft-x.ref).abs().mean()-(x.hard-x.ref).abs().mean())
    ci = evaluate.cluster_bootstrap(common,'subject',diff,n_boot=2000,seed=17)
    files = {'features':config.CACHE_ROOT/'epoch_features.parquet','yasa':config.CACHE_ROOT/'yasa_probs.parquet',
             'recordings':config.DATASET_ROOT/'recordings.csv','audit':config.DATASET_ROOT/'label_audit.csv',
             'script':Path(__file__), **{v:args.repo/'src/sleeplab'/f'{v}.py' for v in ['models','evaluate','inference']}}
    result = {'scope':__doc__, 'nights':len(n), 'people':n.subject.nunique(), 'paired_nights':len(common),
        'undefined':{tag:int((~np.isfinite(n[tag])).sum()) for tag in ['hard','soft']},
        'metrics':metrics,'soft_minus_hard_MAE_95CI':ci,'seconds':time.time()-start,
        'sha256':{name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in files.items()},
        'versions':{v:importlib.metadata.version(v) for v in ['numpy','pandas','lightgbm','scikit-learn']},
        'outer_seed':0,'inner_seeds':list(range(100,105)),'bootstrap_seed':17}
    out = args.out or args.repo/'Mehrshad/results/12_sleep_probability_experiment.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__ == '__main__':
    main()
