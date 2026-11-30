"""Independent checks from raw inputs and saved probability/split exports."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,brier_score_loss,f1_score,precision_score,recall_score
from reconstruct_sensing import file_hash,EXPECTED_MD5
HERE=Path(__file__).resolve().parent

def main():
    nh=json.loads((HERE/'nhanes_results/run_manifest.json').read_text())
    d=pd.read_csv(HERE/'nhanes_results/dataset.csv'); splits=pd.read_csv(HERE/'nhanes_results/split_assignments.csv')
    p=pd.read_csv(HERE/'nhanes_results/test_predictions.csv'); m=pd.read_csv(HERE/'nhanes_results/main_metrics.csv')
    assert len(d)==4995 and int(d.y.sum())==875 and d.SEQN.nunique()==len(d)
    train=d.merge(splits,on='SEQN',validate='one_to_one').query("split=='train'")
    assert len(train)==2997 and len(p)==999 and int(p.y.sum())==175
    assert p.merge(splits,on='SEQN').split.eq('test').all()
    assert abs(train.y.mean()-nh['training_prevalence'])<1e-12
    assert abs(brier_score_loss(p.y,np.full(len(p),train.y.mean()))-nh['baseline_brier'])<1e-12
    for _,r in m.iterrows():
        prob=p[r.model_name]; binary=prob>=r.threshold
        values={'roc_auc':roc_auc_score(p.y,prob),'f1':f1_score(p.y,binary),'precision':precision_score(p.y,binary),'recall':recall_score(p.y,binary),'brier':brier_score_loss(p.y,prob)}
        for key,value in values.items(): assert abs(r[key]-value)<1e-12,(r.model_name,key)
    assert m.loc[m.validation_selected,'model_name'].iloc[0]==m.loc[m.validation_auc.idxmax(),'model_name']
    # Raw-sample audit of one source hour, independent of converter accumulators.
    import zipfile
    local_hourly=pd.read_csv(HERE/'sensing_input/beiwe_hourly_proxy.csv')
    raw=HERE.parent/'reproduction_data/beiwe_2022_raw.zip'
    import os
    if os.environ.get('BEIWE_ARCHIVE'): raw=Path(os.environ['BEIWE_ARCHIVE'])
    if raw.exists():
        assert file_hash(raw)==EXPECTED_MD5
        first=local_hourly.iloc[0]
        with zipfile.ZipFile(raw) as z:
            pieces=[pd.read_csv(z.open(name),usecols=['timestamp','x','y','z']) for name in first.source_files.split('|')]
        sample=pd.concat(pieces,ignore_index=True); sample['timestamp']=pd.to_datetime(sample.timestamp,unit='ms',utc=True)
        hour=pd.Timestamp(first.timestamp)
        sample=sample.loc[sample.timestamp.dt.floor('h').eq(hour)]
        magnitude=np.linalg.norm(sample[['x','y','z']].to_numpy(),axis=1)
        independently=float(magnitude.std(ddof=0)/magnitude.mean())
        assert abs(independently-first.movement_index)<1e-9
        raw_check=True
    else: raw_check=False
    conversion=json.loads((HERE/'sensing_input/conversion_manifest.json').read_text())
    assert len(local_hourly)==880 and local_hourly.participant_id.nunique()==6
    assert file_hash(HERE/'sensing_input/beiwe_hourly_proxy.csv','sha256')==conversion['hourly_output_sha256']
    assert np.allclose(local_hourly.quiet_proxy,1/(1+local_hourly.movement_index),rtol=1e-10,atol=1e-11)
    assert local_hourly.observed_minutes.ge(5).all() and local_hourly.accelerometer_samples.ge(50).all()
    sensing=json.loads((HERE/'sensing_results/run_manifest.json').read_text())
    features=set(sensing['features']); assert not any(c.startswith('future_') or c.startswith('y_') for c in features)
    assert not features.intersection({'participant_id','date','night_quiet_proxy','day_quiet_proxy'})
    ps=pd.read_csv(HERE/'sensing_results/test_predictions.csv'); ms=pd.read_csv(HERE/'sensing_results/main_metrics.csv')
    daily=pd.read_csv(HERE/'sensing_results/daily_features.csv')
    for task,col in [('night_quiet_proxy','future_night_quiet'),('day_quiet_proxy','future_day_quiet')]:
        info=sensing[task]; a,b,c=map(set,[info['train_participants'],info['val_participants'],info['test_participants']])
        assert not (a&b or a&c or b&c) and info['n_total']==40 and info['n_test']==12
        available=daily.loc[daily[col].notna() & (pd.to_datetime(daily.next_date)-pd.to_datetime(daily.date)).eq(pd.Timedelta(days=1))]
        train_values=available.loc[available.participant_id.isin(a),col]
        q=float(train_values.quantile(.25 if task=='night_quiet_proxy' else .75))
        assert abs(q-info['training_proxy_cutoff'])<1e-12
        for _,r in ms.loc[ms.task.eq(task)].iterrows():
            pp=ps.loc[ps.task.eq(task)&ps.model_name.eq(r.model_name)]
            assert len(pp)==12 and set(pp.participant_id)==c
            assert abs(roc_auc_score(pp.y,pp.probability)-r.roc_auc)<1e-12
            assert abs(brier_score_loss(pp.y,pp.probability)-r.brier)<1e-12
            if task=='day_quiet_proxy': assert r.threshold==.5
        if info['n_val_positive'] not in [0,info['n_val']]:
            mm=ms.loc[ms.task.eq(task)]; assert info['validation_selection']==mm.loc[mm.validation_auc.idxmax(),'model_name']
    report={'status':'passed','nhanes_probability_metrics_recomputed':True,'survey_split_membership_checked':True,'training_prevalence_baseline_checked':True,'sensing_raw_hour_independently_recomputed':raw_check,'conversion_hash_and_coverage_checked':True,'sensing_training_only_label_cutoffs_checked':True,'participant_disjointness_checked':True,'predictor_future_outcome_exclusion_checked':True,'validation_based_selection_checked':True}
    (HERE/'validation_results.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__': main()
