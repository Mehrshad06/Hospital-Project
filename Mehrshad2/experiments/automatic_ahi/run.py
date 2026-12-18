"""Nested patient-grouped automatic AHI development experiment. Aggregate exports only."""
import sys, os, json, hashlib, argparse, time
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LinearRegression
from guards import patient_partition, epoch_inputs, complete_grid

def separate(a,b):
    patient_partition(a,b)

def aggregate(frame, count, probability):
    # Deliberately no technician labels accepted by this function.
    epoch_inputs(list(zip(frame.rec_id,frame.epoch)),count,probability)
    w=np.asarray(probability,float)
    if not np.isfinite(w).all() or ((w<0)|(w>1)).any(): raise ValueError('Invalid sleep probability')
    g=frame[['rec_id']].assign(c=np.asarray(count)*w,w=w).groupby('rec_id').sum()
    if (g.w<=0).any(): raise ValueError('Zero predicted sleep')
    return pd.DataFrame({'raw':120*g.c/g.w,'tst':g.w/2})

def calibration(x,y,kind):
    severity=np.digitize(y,[5,15,30]); weights=np.ones(len(y))
    if kind=='balanced_log':
        weights=np.array([1/max((severity==v).sum(),1) for v in severity])
    z=x if kind=='raw' else np.log1p(x)
    target=y if kind=='raw' else np.log1p(y)
    return LinearRegression().fit(np.asarray(z)[:,None],target,sample_weight=weights)

def apply(model,x,kind):
    z=x if kind=='raw' else np.log1p(x)
    y=model.predict(np.asarray(z)[:,None])
    return np.maximum(y if kind=='raw' else np.expm1(y),0)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--repo',type=Path,required=True);parser.add_argument('--data',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    for key,sub in [('EXPORT_ROOT',''),('DATASET_ROOT','dataset'),('CACHE_ROOT','cache')]:os.environ['SLEEPLAB_'+key]=str(args.data/sub)
    sys.path.insert(0,str(args.repo/'src'))
    from sleeplab import dataset,models,inference,evaluate
    rec=dataset.recordings(reviewed_only=True);mapping=rec.set_index('rec_id').subject_id
    f=pd.read_parquet(args.data/'cache/epoch_features.parquet');f=f[f.rec_id.isin(rec.rec_id)].sort_values(['rec_id','epoch']).reset_index(drop=True)
    if f.duplicated(['rec_id','epoch']).any() or not f.subject_id.eq(f.rec_id.map(mapping)).all(): raise ValueError('Invalid identity/epoch mapping')
    yp=pd.read_parquet(args.data/'cache/yasa_probs.parquet')
    if yp.duplicated(['rec_id','epoch']).any(): raise ValueError('Duplicate YASA keys')
    # Context constructed on all epochs before selecting labelled training rows.
    s=inference.staging_table(f,yp,group='rec_id');sc=inference.staging_columns(s)
    if s[['yasa_'+v for v in inference.STAGES]].isna().any().any(): raise ValueError('Missing YASA input')
    d=models.apnea_epochs(f,rec);ac=models.feature_columns(d)
    forbidden=set(models.META_COLS+models.label_columns(f)) - {"time_h"}
    if forbidden.intersection(ac) or forbidden.intersection(sc):raise ValueError('Target feature leakage')
    # Diagnostic, non-treatment nights only. No stage filtering of test epochs.
    eligible=rec[rec.study_type.eq('diagnostic') & rec.rec_id.isin(d.rec_id)]
    a=s[s.rec_id.isin(eligible.rec_id)].reset_index(drop=True)
    for rid, q in a.groupby('rec_id'):
        meta=dataset.load_meta(rid)
        complete_grid(q.epoch.to_list(),int(meta['duration_s']//30))
    if a.on_cpap.any():raise ValueError('Diagnostic night includes CPAP; needs a separate protocol')
    reference=rec.set_index('rec_id').calc_AHI
    audit=[];parts=[];selection=[];start=time.time()
    def predict(train_people,test_people,seed):
        separate(train_people,test_people)
        st=s[s.subject_id.isin(train_people)&s.stage.isin(inference.STAGES)]
        ev=d[d.subject_id.isin(train_people)]
        test=a[a.subject_id.isin(test_people)]
        classifier=lgb.LGBMClassifier(n_estimators=500,learning_rate=.05,num_leaves=63,min_child_samples=50,subsample=.8,subsample_freq=1,colsample_bytree=.6,class_weight='balanced',verbose=-1,n_jobs=4,random_state=seed)
        classifier.fit(st[sc],st.stage.map({v:i for i,v in enumerate(inference.STAGES)}))
        if not np.array_equal(classifier.classes_,np.arange(5)):raise ValueError('Missing stage class')
        p=classifier.predict_proba(test[sc]);count=models.poisson_model(seed).set_params(n_jobs=4).fit(ev[ac],ev.n_ah_start).predict(test[ac])
        hard=aggregate(test,count,(p.argmax(1)!=0).astype(float));soft=aggregate(test,count,1-p[:,0])
        joined=hard.join(soft,lsuffix='_hard',rsuffix='_soft')
        # Fixed alternative: learn the expected sleep-associated count on BOTH
        # labelled wake and sleep epochs. At inference sum unconditional counts,
        # avoiding a second multiplication by sleep probability in the numerator.
        wake_train=a[a.subject_id.isin(train_people)&a.stage.isin(inference.STAGES)]
        target=wake_train.n_ah_start.to_numpy()*wake_train.stage.isin(inference.STAGES[1:]).to_numpy()
        wake_model=models.poisson_model(seed).set_params(n_jobs=4).fit(wake_train[ac],target)
        wc=wake_model.predict(test[ac])
        if not np.isfinite(wc).all() or (wc<0).any():raise ValueError('Invalid wake-aware counts')
        summed=test[['rec_id']].assign(c=wc).groupby('rec_id').c.sum()
        joined['raw_wake']=60*summed/joined.tst_hard
        joined['tst_wake']=joined.tst_hard
        binary=lgb.LGBMClassifier(n_estimators=300,learning_rate=.05,num_leaves=31,min_child_samples=50,verbose=-1,n_jobs=4,random_state=seed)
        binary.fit(st[sc],st.stage.isin(inference.STAGES[1:]).astype(int))
        bs=binary.predict_proba(test[sc])[:,1]
        binary_est=aggregate(test,count,bs)
        joined['raw_binary']=binary_est.raw
        joined['tst_binary']=binary_est.tst
        return joined
    people=np.array(sorted(eligible.subject_id.unique()))
    for seed in [17,29,43]:
        for fold,(tr,te) in enumerate(evaluate.random_subject_folds(people,5,seed)):
            train_people=people[tr];test_people=people[te];separate(train_people,test_people)
            inside=[]
            for j,(it,iv) in enumerate(evaluate.random_subject_folds(train_people,4,seed*10+fold)):
                separate(train_people[it],test_people);separate(train_people[iv],test_people)
                inside.append(predict(train_people[it],train_people[iv],seed))
            inner=pd.concat(inside);inner['reference']=reference.reindex(inner.index);inner['subject']=mapping.reindex(inner.index)
            rule,kind='wake','log'
            outer=predict(train_people,test_people,seed)
            out=pd.DataFrame(index=outer.index);out['reference']=reference.reindex(out.index);out['subject']=mapping.reindex(out.index)
            for name,r,k in [('baseline','hard','log'),('wake_aware',rule,kind),('binary_sleep','binary','log')]:
                model=calibration(inner['raw_'+r].to_numpy(),inner.reference.to_numpy(),k)
                out[name]=apply(model,outer['raw_'+r].to_numpy(),k)
                out[name+'_tst']=outer['tst_'+r]
            out['tst_reference']=a[a.rec_id.isin(out.index)].groupby('rec_id').is_sleep.sum().reindex(out.index)/2
            out['seed']=seed;parts.append(out)
            audit.append(dict(seed=seed,fold=fold,train_people=len(tr),test_people=len(te),overlap=0,inner_folds=4))
            selection.append(dict(seed=seed,fold=fold,rule=rule,calibration=kind,selection='fixed before evaluation'))
            pd.DataFrame(audit).to_csv(args.out/'progress.csv',index=False)
            print(f'seed {seed} fold {fold+1}: {time.time()-start:.0f}s',flush=True)
    alln=pd.concat(parts);metrics=[];strata=[];ci=[]
    for seed,n in alln.groupby('seed'):
        for method in ['baseline','wake_aware','binary_sleep']:
            metrics.append(dict(seed=seed,method=method,TST_MAE_minutes=float((n[method+'_tst']-n.tst_reference).abs().mean()),**evaluate.ahi_agreement(n.reference.to_numpy(),n[method].to_numpy())))
            for group in range(4):
                q=n[np.digitize(n.reference,[5,15,30])==group];e=q[method]-q.reference
                strata.append(dict(seed=seed,method=method,severity=['below5','mild','moderate','severe'][group],nights=len(q),people=q.subject.nunique(),MAE=e.abs().mean(),bias=e.mean()))
        delta=evaluate.cluster_bootstrap(n,'subject',lambda q:float((q.wake_aware-q.reference).abs().mean()-(q.baseline-q.reference).abs().mean()),n_boot=1000,seed=seed)
        ci.append(dict(seed=seed,delta_MAE=delta[0],low=delta[1],high=delta[2]))
    for name,rows in [('metrics',metrics),('severity_errors',strata),('split_audit',audit),('selection',selection),('paired_ci',ci)]:pd.DataFrame(rows).to_csv(args.out/(name+'.csv'),index=False)
    files=[args.data/'cache/epoch_features.parquet',args.data/'cache/yasa_probs.parquet',args.data/'dataset/recordings.csv',args.data/'dataset/label_audit.csv',Path(__file__)]
    (args.out/'provenance.json').write_text(json.dumps(dict(nights=eligible.rec_id.nunique(),people=len(people),test_epochs='All cached epochs of eligible diagnostic nights; no technician stage filtering',hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},seconds=time.time()-start),indent=2))
    print(pd.DataFrame(metrics).to_string(index=False))

if __name__=='__main__':main()

