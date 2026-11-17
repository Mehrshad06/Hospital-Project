"""Read-only data audit and paired subject-CV temporal staging experiment.

All writes are restricted to the selected Mehrshad2 output directory. No patient
rows, signals, identifiers or model weights are exported. Existing modules are
imported with bytecode writing disabled. Transition score strength is fixed at
0.2 before evaluation; this is a tempered discriminative sequence decoder, not
a generative HMM or a calibrated probability model.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import os

import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, confusion_matrix

STAGES = ['W','N1','N2','N3','R']


def transition_matrix(frame):
    counts = np.ones((5,5), dtype=float)  # Laplace smoothing
    for _, d in frame.groupby('rec_id'):
        d = d.sort_values('epoch')
        y = d.stage.map(dict(zip(STAGES,range(5)))).to_numpy()
        adjacent = np.diff(d.epoch.to_numpy()) == 1
        np.add.at(counts,(y[:-1][adjacent],y[1:][adjacent]),1)
    return counts/counts.sum(1,keepdims=True)


def decode(p, transition, strength=.2):
    if len(p)==0:
        return np.empty(0,dtype=int)
    emission = np.log(np.clip(p,1e-12,1))
    score = emission[0].copy()
    back = np.zeros((len(p),5),dtype=int)
    trans = strength*np.log(transition)
    for t in range(1,len(p)):
        candidate = score[:,None]+trans
        back[t] = candidate.argmax(axis=0)
        score = candidate.max(axis=0)+emission[t]
    result = np.empty(len(p),dtype=int)
    result[-1] = score.argmax()
    for t in range(len(p)-1,0,-1):
        result[t-1] = back[t,result[t]]
    return result


def smooth_nights(frame,p,trans):
    pred=np.empty(len(frame),dtype=int)
    for _, idx in frame.groupby('rec_id',sort=False).indices.items():
        idx=np.asarray(idx)
        idx=idx[np.argsort(frame.iloc[idx].epoch.to_numpy())]
        cuts=np.r_[0,np.flatnonzero(np.diff(frame.iloc[idx].epoch.to_numpy())!=1)+1,len(idx)]
        for a,b in zip(cuts[:-1],cuts[1:]):
            block=idx[a:b]
            pred[block]=decode(p[block],trans)
    return pred


def metrics(y,p):
    return {'accuracy':accuracy_score(y,p),'kappa':cohen_kappa_score(y,p),
            'macro_F1':f1_score(y,p,average='macro',labels=range(5),zero_division=0),
            **{f'F1_{s}':v for s,v in zip(STAGES,f1_score(y,p,average=None,labels=range(5),zero_division=0))}}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--seeds',type=int,nargs='+',default=[17,29,43])
    args=ap.parse_args()
    out=args.out.resolve()
    for sub in ['results','figures']:
        (out/sub).mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(args.repo/'src'))
    from sleeplab import dataset,config,inference,evaluate
    start=time.time()
    # Hash all existing repository files except Git and this new study folder.
    snapshot={str(p.relative_to(args.repo)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in args.repo.rglob('*') if p.is_file() and '.git' not in p.parts and 'Mehrshad2' not in p.parts}
    raw_root=Path(r'C:\Me\Hosbital_Rasol\1_dont_edit')
    extension={}
    for base, dirs, names in os.walk(raw_root):
        for name in names:
            p=Path(base)/name
            key=p.suffix.lower() or '(none)'
            item=extension.setdefault(key,{'files':0,'bytes':0})
            item['files']+=1
            item['bytes']+=p.stat().st_size
    pd.DataFrame.from_dict(extension,orient='index').rename_axis('extension').to_csv(out/'results/raw_inventory.csv')
    rec=dataset.recordings()
    reviewed=dataset.recordings(reviewed_only=True)
    quality=[]; event_types={}; errors=[]
    for rid in rec.rec_id:
        meta=dataset.load_meta(rid)
        hyp=dataset.load_hypnogram(rid)
        ev=dataset.load_events(rid)
        if hyp.epoch.duplicated().any(): errors.append('duplicate_hypnogram_epochs')
        for typ,n in ev['type'].value_counts().items():
            event_types[typ]=event_types.get(typ,0)+int(n)
        for group,(names,fs,dtype) in dataset.GROUPS.items():
            arr,actual_fs,actual_names=dataset.load_signals(rid,group)
            if arr.shape[0]!=len(names) or actual_fs!=fs: errors.append('signal_schema_mismatch')
            for c,x in zip(actual_names,arr):
                finite=0
                for a in range(0,len(x),1000000): finite+=int(np.isfinite(x[a:a+1000000]).sum())
                quality.append({'group':group,'channel':c,'valid_fraction':finite/max(len(x),1),'samples':len(x)})
    q=pd.DataFrame(quality)
    q.groupby(['group','channel']).agg(nights=('samples','size'),median_valid_fraction=('valid_fraction','median'),
        min_valid_fraction=('valid_fraction','min'),total_samples=('samples','sum')).to_csv(out/'results/signal_quality.csv')
    pd.Series(event_types,name='events').rename_axis('type').to_csv(out/'results/event_inventory.csv')
    audit={'nights':len(rec),'people':rec.subject_id.nunique(),'reviewed_nights':len(reviewed),
           'reviewed_people':reviewed.subject_id.nunique(),'signal_schema_errors':errors,
           'raw_inventory_scope':'File sizes/extensions only; raw binary content not decoded again.',
           'signal_audit_scope':'All canonical signal samples scanned for finite values; not a clinical artifact review.'}
    (out/'results/data_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print('Audit complete:',len(rec),'nights;',round(time.time()-start),'seconds',flush=True)
    f=pd.read_parquet(config.CACHE_ROOT/'epoch_features.parquet')
    f=f[f.rec_id.isin(reviewed.rec_id)&f.stage.isin(STAGES)].sort_values(['rec_id','epoch']).reset_index(drop=True)
    yp=pd.read_parquet(config.CACHE_ROOT/'yasa_probs.parquet')
    assert not f.duplicated(['rec_id','epoch']).any()
    assert not yp.duplicated(['rec_id','epoch']).any()
    s=inference.staging_table(f,yp,group='rec_id')
    assert len(s)==len(f)
    assert np.isfinite(s[[f'yasa_{c}' for c in STAGES]].to_numpy()).all()
    cols=inference.staging_columns(s)
    y=s.stage.map(dict(zip(STAGES,range(5)))).to_numpy()
    rows=[]; deltas=[]; cm={k:np.zeros((5,5),int) for k in ['baseline','temporal']}
    for seed in args.seeds:
        base=np.empty(len(s),int); temporal=np.empty(len(s),int)
        for fold,(tr,te) in enumerate(evaluate.random_subject_folds(s.subject_id.to_numpy(),5,seed)):
            assert not set(s.iloc[tr].subject_id)&set(s.iloc[te].subject_id)
            m=lgb.LGBMClassifier(n_estimators=500,learning_rate=.05,num_leaves=63,min_child_samples=50,
                subsample=.8,subsample_freq=1,colsample_bytree=.6,class_weight='balanced',verbose=-1,n_jobs=4,random_state=0)
            m.fit(s.iloc[tr][cols],y[tr])
            p=m.predict_proba(s.iloc[te][cols])
            assert np.array_equal(m.classes_,np.arange(5))
            base[te]=p.argmax(1)
            temporal[te]=smooth_nights(s.iloc[te].reset_index(drop=True),p,transition_matrix(s.iloc[tr]))
            print('seed',seed,'fold',fold+1,'elapsed',round(time.time()-start),flush=True)
        for name,pred in [('baseline',base),('temporal',temporal)]:
            mt=metrics(y,pred)
            tst=s.assign(true_sleep=y!=0,pred_sleep=pred!=0).groupby('rec_id')[['true_sleep','pred_sleep']].sum()/2
            mt['TST_MAE_min']=float((tst.pred_sleep-tst.true_sleep).abs().mean())
            rows.append({'seed':seed,'model':name,'epochs':len(s),'nights':s.rec_id.nunique(),'people':s.subject_id.nunique(),**mt})
            cm[name]+=confusion_matrix(y,pred,labels=range(5))
        # Paired subject bootstrap; repeated splits are not independent samples.
        boot=pd.DataFrame({'subject':s.subject_id,'y':y,'base':base,'temporal':temporal})
        fn=lambda d: cohen_kappa_score(d.y,d.temporal)-cohen_kappa_score(d.y,d.base)
        ci=evaluate.cluster_bootstrap(boot,'subject',fn,n_boot=500,seed=seed)
        deltas.append({'seed':seed,'delta_kappa':ci[0],'CI_low':ci[1],'CI_high':ci[2]})
        pd.DataFrame(rows).to_csv(out/'results/staging_metrics.csv',index=False)
        pd.DataFrame(deltas).to_csv(out/'results/paired_deltas.csv',index=False)
    results=pd.DataFrame(rows)
    results.groupby('model').agg({c:['mean','std','min','max'] for c in ['accuracy','kappa','macro_F1','F1_N1','TST_MAE_min']}).to_csv(out/'results/staging_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for name,g in results.groupby('model'):
        axes[0].plot(g.seed,g.kappa,'o-',label=name)
        axes[1].plot(g.seed,g.TST_MAE_min,'o-',label=name)
    for ax,lab in zip(axes,['Cohen kappa','TST MAE (minutes)']):
        ax.set(xlabel='Subject split seed',ylabel=lab); ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'figures/paired_comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,(name,c) in zip(axes,cm.items()):
        norm=c/c.sum(1,keepdims=True)
        ax.imshow(norm,vmin=0,vmax=1,cmap='Blues')
        for i in range(5):
            for j in range(5): ax.text(j,i,f'{norm[i,j]:.2f}',ha='center',va='center',color='white' if norm[i,j]>.5 else 'black')
        ax.set(xticks=range(5),yticks=range(5),xticklabels=STAGES,yticklabels=STAGES,xlabel='Predicted',ylabel='Reference',title=name)
        pd.DataFrame(c,index=STAGES,columns=STAGES).to_csv(out/f'results/confusion_{name}.csv')
    fig.tight_layout();fig.savefig(out/'figures/confusion_matrices.png',dpi=180);plt.close(fig)
    changed=[name for name,h in snapshot.items() if not (args.repo/name).exists() or hashlib.sha256((args.repo/name).read_bytes()).hexdigest()!=h]
    prov={'seeds':args.seeds,'transition_strength':.2,'bootstrap_resamples_per_seed':500,'changed_existing_files':changed,
          'seconds':time.time()-start,'versions':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','lightgbm','matplotlib']},
          'input_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [config.CACHE_ROOT/'epoch_features.parquet',config.CACHE_ROOT/'yasa_probs.parquet',config.DATASET_ROOT/'label_audit.csv']}}
    (out/'results/provenance.json').write_text(json.dumps(prov,indent=2),encoding='utf-8')
    print(results.to_string(index=False),flush=True)
    if changed: raise RuntimeError('Existing repository files changed during the run')


if __name__=='__main__': main()
