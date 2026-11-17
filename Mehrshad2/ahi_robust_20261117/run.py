"""Fixed robust AHI calibration comparison; nested subject CV, aggregate exports only."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import json,hashlib,time,argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def disjoint(a,b):
    if set(a)&set(b): raise ValueError('Subject leakage detected')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--repo',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(args.repo/'src'))
    from sleeplab import config,dataset,models,evaluate
    rec=dataset.recordings(reviewed_only=True)
    f=pd.read_parquet(config.CACHE_ROOT/'epoch_features.parquet')
    f=f[f.rec_id.isin(rec.rec_id)]
    if f.duplicated(['rec_id','epoch']).any():raise ValueError('Duplicate epoch keys')
    if f.groupby('rec_id').subject_id.nunique().max()!=1:raise ValueError('Inconsistent subject mapping')
    mapping=rec.set_index('rec_id').subject_id
    if not f.subject_id.eq(f.rec_id.map(mapping)).all():raise ValueError('Subject IDs disagree with metadata')
    d=models.apnea_epochs(f,rec);cols=models.feature_columns(d)
    assert not set(cols)&set(models.label_columns(d))
    ref=rec.set_index('rec_id').calc_AHI
    def night(frame,p):
        g=frame.assign(pred=p).groupby('rec_id');return g.pred.sum()/(g.size()/120)
    def fit(frame):return models.poisson_model().set_params(n_jobs=4).fit(frame[cols],frame.n_ah_start)
    rows=[];sub=[];checks=[];cis=[];start=time.time()
    cohort=rec[rec.rec_id.isin(d.rec_id)].copy()
    cohort['severity']=pd.cut(cohort.calc_AHI,[-np.inf,5,15,30,np.inf],right=False,labels=['below5','mild','moderate','severe'])
    cohort.groupby('severity',observed=False).agg(nights=('rec_id','size'),people=('subject_id','nunique')).to_csv(out/'cohort.csv')
    for seed in [17,29,43]:
        parts=[]
        for k,(tr,te) in enumerate(evaluate.random_subject_folds(d.subject_id.to_numpy(),5,seed)):
            train=d.iloc[tr].reset_index(drop=True);test=d.iloc[te]
            disjoint(train.subject_id,test.subject_id)
            inner=np.full(len(train),np.nan)
            for a,b in evaluate.random_subject_folds(train.subject_id.to_numpy(),4,seed*10+k):
                disjoint(train.iloc[a].subject_id,train.iloc[b].subject_id)
                disjoint(train.iloc[a].subject_id,test.subject_id)
                inner[b]=fit(train.iloc[a]).predict(train.iloc[b][cols])
            assert np.isfinite(inner).all()
            x=night(train,inner);y=ref.reindex(x.index)
            cal=models.fit_ahi_calibration(x.to_numpy(),y.to_numpy())
            robust=HuberRegressor(epsilon=1.35,alpha=.0001,max_iter=1000).fit(np.log1p(x.to_numpy())[:,None],np.log1p(y.to_numpy()))
            pred=night(test,fit(train).predict(test[cols]))
            z=pd.DataFrame({'reference':ref.reindex(pred.index),'baseline':models.apply_ahi_calibration(pred.to_numpy(),cal),
                 'robust':np.clip(np.expm1(robust.predict(np.log1p(pred.to_numpy())[:,None])),0,None),'subject':mapping.reindex(pred.index)})
            parts.append(z)
            checks.append({'seed':seed,'fold':k,'train_people':train.subject_id.nunique(),'test_people':test.subject_id.nunique(),'subject_overlap':0,'inner_folds_verified':4})
            print('seed',seed,'fold',k+1,'seconds',round(time.time()-start),flush=True)
        n=pd.concat(parts)
        for name in ['baseline','robust']:
            mt=evaluate.ahi_agreement(n.reference.to_numpy(),n[name].to_numpy())
            rows.append({'seed':seed,'model':name,**mt})
            for sev,lo,hi in [('below5',0,5),('mild',5,15),('moderate',15,30),('severe',30,np.inf)]:
                q=n[n.reference.ge(lo)&n.reference.lt(hi)]
                sub.append({'seed':seed,'model':name,'severity':sev,'nights':len(q),'people':q.subject.nunique(),
                    'MAE':float((q[name]-q.reference).abs().mean()),'bias':float((q[name]-q.reference).mean())})
        fn=lambda q:float((q.robust-q.reference).abs().mean()-(q.baseline-q.reference).abs().mean())
        ci=evaluate.cluster_bootstrap(n,'subject',fn,n_boot=1000,seed=seed)
        cis.append({'seed':seed,'delta_MAE':ci[0],'CI_low':ci[1],'CI_high':ci[2]})
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False);pd.DataFrame(sub).to_csv(out/'severity_errors.csv',index=False)
    pd.DataFrame(checks).to_csv(out/'split_audit.csv',index=False);pd.DataFrame(cis).to_csv(out/'paired_ci.csv',index=False)
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for name,g in pd.DataFrame(rows).groupby('model'):
        ax[0].plot(g.seed,g.mae,'o-',label=name);ax[1].plot(g.seed,g.severity_accuracy,'o-',label=name)
    for a,label in zip(ax,['AHI MAE (/h)','Severity accuracy']):a.set(xlabel='Subject split seed',ylabel=label);a.legend();a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    files=[config.CACHE_ROOT/'epoch_features.parquet',config.DATASET_ROOT/'recordings.csv',config.DATASET_ROOT/'label_audit.csv']
    (out/'provenance.json').write_text(json.dumps({'scope':'Development cohort, scored sleep, fixed Huber calibration, no external evaluation','seeds':[17,29,43],
        'subject_overlap_checks':len(checks),'input_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},'seconds':time.time()-start},indent=2))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

if __name__=='__main__':main()
