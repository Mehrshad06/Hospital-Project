"""Diagnostic analysis of raw automatic AHI. No case-level output."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import sys
import time
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr

def breakdown(pred_count_true_sleep, pred_count_auto_sleep, true_count, auto_hours, true_hours):
    values = np.asarray([pred_count_true_sleep,pred_count_auto_sleep,true_count,auto_hours,true_hours],float)
    if not np.isfinite(values).all() or (values < 0).any() or min(auto_hours,true_hours) <= 0:
        raise ValueError("Invalid decomposition inputs")
    counting = (pred_count_true_sleep-true_count)/auto_hours
    gating = (pred_count_auto_sleep-pred_count_true_sleep)/auto_hours
    duration = true_count*(1/auto_hours-1/true_hours)
    total = pred_count_auto_sleep/auto_hours-true_count/true_hours
    if not np.isclose(counting+gating+duration,total):
        raise ValueError("Accounting failure")
    return counting,gating,duration

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args = ap.parse_args()
    for key,sub in [("DATASET_ROOT","dataset"),("CACHE_ROOT","cache")]:
        os.environ["SLEEPLAB_"+key] = str(args.data/sub)
    sys.path.insert(0,str(args.repo/"src"))
    sys.path.insert(0,str(Path(__file__).parents[1]/"automatic_ahi"))
    from guards import patient_partition,complete_grid
    from sleeplab import dataset,models,inference,evaluate
    args.out.mkdir(parents=True,exist_ok=True)
    rec = dataset.recordings(reviewed_only=True)
    ref = rec.set_index("rec_id")
    f = pd.read_parquet(args.data/"cache/epoch_features.parquet")
    f = f[f.rec_id.isin(rec.rec_id)].sort_values(["rec_id","epoch"]).reset_index(drop=True)
    if f.duplicated(["rec_id","epoch"]).any() or not f.subject_id.eq(f.rec_id.map(ref.subject_id)).all():
        raise ValueError("Invalid feature identity or grid")
    yp = pd.read_parquet(args.data/"cache/yasa_probs.parquet")
    if yp.duplicated(["rec_id","epoch"]).any():
        raise ValueError("Duplicate YASA input")
    s = inference.staging_table(f,yp,group="rec_id")
    stages = inference.STAGES
    probs = s[["yasa_"+v for v in stages]].to_numpy()
    if not np.isfinite(probs).all() or (probs<0).any() or not np.allclose(probs.sum(1),1,atol=.002):
        raise ValueError("Invalid YASA probabilities")
    d = models.apnea_epochs(f,rec)
    eligible = rec[rec.study_type.eq("diagnostic") & rec.rec_id.isin(d.rec_id)]
    a = s[s.rec_id.isin(eligible.rec_id)].copy()
    if a.on_cpap.any():
        raise ValueError("Unexpected treatment")
    for rid,q in a.groupby("rec_id"):
        complete_grid(q.epoch.to_list(),int(dataset.load_meta(rid)["duration_s"]//30))
    sc,ac = inference.staging_columns(s),models.feature_columns(d)
    forbidden=set(models.META_COLS+models.label_columns(f))-{"time_h"}
    if forbidden.intersection(sc+ac):
        raise ValueError("Target feature leakage")
    people = np.array(sorted(eligible.subject_id.unique()))
    rows,checks = [],[]
    start = time.time()
    for seed in (17,29,43):
        for fold,(tr,te) in enumerate(evaluate.random_subject_folds(people,5,seed)):
            train_people,test_people=people[tr],people[te]
            patient_partition(train_people,test_people)
            st=s[s.subject_id.isin(train_people)&s.stage.isin(stages)]
            ev=d[d.subject_id.isin(train_people)]
            test=a[a.subject_id.isin(test_people)].copy()
            patient_partition(st.subject_id,test.subject_id)
            patient_partition(ev.subject_id,test.subject_id)
            stage=lgb.LGBMClassifier(n_estimators=500,learning_rate=.05,num_leaves=63,
                min_child_samples=50,subsample=.8,subsample_freq=1,colsample_bytree=.6,
                class_weight="balanced",verbose=-1,n_jobs=4,random_state=seed)
            stage.fit(st[sc],st.stage.map({v:i for i,v in enumerate(stages)}))
            if not np.array_equal(stage.classes_,np.arange(5)):
                raise ValueError("Missing stage class")
            pred_sleep=stage.predict_proba(test[sc]).argmax(1)!=0
            count=models.poisson_model(seed).set_params(n_jobs=4).fit(ev[ac],ev.n_ah_start).predict(test[ac])
            if not np.isfinite(count).all() or (count<0).any():
                raise ValueError("Invalid count prediction")
            # Technician labels below are used only after both predictions exist.
            true_sleep=test.stage.isin(stages[1:]).to_numpy()
            valid=test.stage.isin(stages).to_numpy()
            missing=test[ac].isna().mean(axis=1).to_numpy()
            test=test.assign(pred_sleep=pred_sleep,pred_count=count,true_sleep=true_sleep,
                valid_stage=valid,missing=missing)
            for rid,q in test.groupby("rec_id"):
                true_h=q.true_sleep.sum()/120
                pred_h=q.pred_sleep.sum()/120
                n=float((q.n_ah_start*q.true_sleep).sum())
                reference=float(ref.loc[rid,"calc_AHI"])
                if not np.isclose(n/true_h,reference,atol=.01):
                    raise ValueError("Reference count mismatch")
                ctrue=float((q.pred_count*q.true_sleep).sum())
                cauto=float((q.pred_count*q.pred_sleep).sum())
                ce,ge,de=breakdown(ctrue,cauto,n,pred_h,true_h)
                nvalid=int(q.valid_stage.sum())
                rows.append(dict(seed=seed,person=ref.loc[rid,"subject_id"],rid=rid,
                    reference=reference,raw=cauto/pred_h,
                    counting=ce,gating=ge,duration=de,
                    true_time_only= cauto/true_h,
                    true_gate_and_time=ctrue/true_h,
                    tst_error=(pred_h-true_h)*60,
                    false_sleep_minutes=float((q.pred_sleep & ~q.true_sleep & q.valid_stage).sum()/2),
                    missed_sleep_minutes=float((~q.pred_sleep & q.true_sleep).sum()/2),
                    unknown_stage_minutes=float((~q.valid_stage).sum()/2),
                    feature_missing=float(q.missing.mean()),
                    spo2_valid=float(q.spo2_valid_frac.mean())))
            checks.append(dict(seed=seed,fold=fold,train_people=len(tr),test_people=len(te),overlap=0))
            pd.DataFrame(checks).to_csv(args.out/"progress.csv",index=False)
            print(seed,fold+1,round(time.time()-start),flush=True)
    n=pd.DataFrame(rows)
    if n.duplicated(["seed","rid"]).any() or len(n)!=len(eligible)*3:
        raise ValueError("Incomplete test coverage")
    summaries,links=[],[]
    for seed,block in n.groupby("seed"):
        block=block.copy()
        block["abs_raw_error"]=(block.raw-block.reference).abs()
        for name,lo,hi in [("all",0,np.inf),("below5",0,5),("mild",5,15),("moderate",15,30),("severe",30,np.inf)]:
            q=block[block.reference.ge(lo)&block.reference.lt(hi)]
            result=dict(seed=seed,group=name,nights=len(q),people=q.person.nunique(),
                raw_MAE=float(q.abs_raw_error.mean()),
                raw_bias=float((q.raw-q.reference).mean()),
                diagnostic_true_time_MAE=float((q.true_time_only-q.reference).abs().mean()),
                diagnostic_true_gate_and_time_MAE=float((q.true_gate_and_time-q.reference).abs().mean()))
            for col in ["counting","gating","duration","tst_error","false_sleep_minutes",
                        "missed_sleep_minutes","unknown_stage_minutes","feature_missing","spo2_valid"]:
                result[col+"_mean"]=float(q[col].mean())
                if col in ["counting","gating","duration","tst_error"]:
                    result[col+"_abs_mean"]=float(q[col].abs().mean())
            summaries.append(result)
            for col in ["spo2_valid","feature_missing","false_sleep_minutes","missed_sleep_minutes"]:
                rho=spearmanr(q[col],q.abs_raw_error).statistic if q[col].nunique()>1 else np.nan
                links.append(dict(seed=seed,group=name,measure=col,nights=len(q),rho=rho))
    pd.DataFrame(summaries).to_csv(args.out/"error_sources.csv",index=False)
    pd.DataFrame(links).to_csv(args.out/"exploratory_associations.csv",index=False)
    pd.DataFrame(checks).to_csv(args.out/"split_audit.csv",index=False)
    files=[Path(__file__),args.data/"cache/epoch_features.parquet",args.data/"cache/yasa_probs.parquet",
           args.data/"dataset/recordings.csv",args.data/"dataset/label_audit.csv"]
    (args.out/"provenance.json").write_text(json.dumps(dict(
        scope="Raw pre-calibration error diagnosis, development cohort. Counterfactual technician inputs are evaluation only.",
        hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        versions={p:metadata.version(p) for p in ["numpy","pandas","lightgbm","scikit-learn","scipy"]},
        seconds=time.time()-start),indent=2))
    print(pd.DataFrame(summaries).groupby("group")[["raw_MAE","counting_abs_mean","gating_abs_mean","duration_abs_mean"]].mean())

if __name__=="__main__":
    main()
