"""Generate a new fixed-comparison runner without modifying the previous study."""
from pathlib import Path
root=Path(__file__).resolve().parent
source=(root.parent/'auto_study/run.py').read_text(encoding='utf-8-sig')
source=source.replace('from sklearn.linear_model import LinearRegression', 'from sklearn.linear_model import LinearRegression\nfrom guards import patient_partition, epoch_inputs, complete_grid')
source=source.replace("if set(a) & set(b): raise ValueError('Patient overlap')",'patient_partition(a,b)')
source=source.replace('w=np.asarray(probability,float)',"epoch_inputs(list(zip(frame.rec_id,frame.epoch)),count,probability)\n    w=np.asarray(probability,float)")
source=source.replace("if a.on_cpap.any():", "for rid, q in a.groupby('rec_id'):\n        meta=dataset.load_meta(rid)\n        complete_grid(q.epoch.to_list(),int(meta['duration_s']//30))\n    if a.on_cpap.any():")
source=source.replace("return hard.join(soft,lsuffix='_hard',rsuffix='_soft')", """joined=hard.join(soft,lsuffix='_hard',rsuffix='_soft')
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
        return joined""")
# Remove data-driven candidate selection. The new comparison is fixed in advance.
start=source.index('            candidates=[]')
end=source.index('            outer=predict',start)
source=source[:start]+"            rule,kind='wake','log'\n"+source[end:]
source=source.replace("('selected',rule,kind)","('selected',rule,kind)")
source=source.replace('inner_macro_MAE=min(candidates)[0]',"selection='fixed before evaluation'")
source=source.replace("'selected'", "'wake_aware'")
source=source.replace('q.selected-q.reference','q.wake_aware-q.reference')
(root/'run.py').write_text(source,encoding='utf-8')
