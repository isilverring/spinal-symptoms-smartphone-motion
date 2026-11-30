"""Exploratory phone-motion analysis after reconstruct_sensing.py.
Hourly accelerometer summaries are aggregated into participant-day features.
"""
from pathlib import Path
import json, hashlib, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score,f1_score
import nhanes_analysis as nh

HERE=Path(__file__).resolve().parent
INPUT=HERE/'sensing_input/beiwe_hourly_proxy.csv'
OUT=HERE/'sensing_results'; OUT.mkdir(exist_ok=True)
from sensing_aggregates import _make_daily_aggregates,_add_rolling_features

def main():
    events=pd.read_csv(INPUT); events['timestamp']=pd.to_datetime(events.timestamp,utc=True).dt.tz_convert('America/New_York')
    events['activity_value']=events.movement_index
    daily=_make_daily_aggregates(events,22,5)
    events['date']=events.timestamp.dt.floor('D')
    events['is_night']=events.timestamp.dt.hour.ge(22)|events.timestamp.dt.hour.lt(5)
    summaries=[]
    for (pid,date),g in events.groupby(['participant_id','date']):
        night=g.loc[g.is_night]; day=g.loc[~g.is_night]
        summaries.append({'participant_id':pid,'date':date,'night_quiet_proxy':night.quiet_proxy.mean() if len(night)>=2 else np.nan,'day_quiet_proxy':day.quiet_proxy.mean() if len(day)>=4 else np.nan,'night_observed_hours':len(night),'day_observed_hours':len(day),'observed_minutes_sum':g.observed_minutes.sum(),'accelerometer_samples_sum':g.accelerometer_samples.sum()})
    daily=daily.merge(pd.DataFrame(summaries),on=['participant_id','date'],validate='one_to_one')
    daily=_add_rolling_features(daily,3)
    daily['next_date']=daily.groupby('participant_id').date.shift(-1)
    daily['future_night_quiet']=daily.groupby('participant_id').night_quiet_proxy.shift(-1)
    daily['future_day_quiet']=daily.groupby('participant_id').day_quiet_proxy.shift(-1)
    consecutive=(daily.next_date-daily.date).eq(pd.Timedelta(days=1))
    bases=['event_count','activity_mean','activity_std','activity_max','night_observed_hours','observed_minutes_sum','accelerometer_samples_sum','weekend','night_quiet_proxy','day_quiet_proxy']
    features=[c for c in bases if c not in ['night_quiet_proxy','day_quiet_proxy']]
    features += [f'{c}_lag{lag}' for c in bases for lag in [1,2,3]]
    features += [f'{c}_rollmean_3' for c in bases]
    daily.to_csv(OUT/'daily_features.csv',index=False)
    rows=[]; manifest={'source_doi':'10.5281/zenodo.6471045','raw_archive_md5':'023bd3ba4f4da4a8ad09ebeb4c2f89af','hourly_input_sha256':hashlib.sha256(INPUT.read_bytes()).hexdigest(),'n_hourly_rows':len(events),'n_daily_rows':len(daily),'n_participants':daily.participant_id.nunique(),'raw_to_hourly_conversion_reproduced':True,'conversion_description':'hourly accelerometer norm summaries; see reconstruct_sensing.py','aggregation_timezone':'America/New_York (UTC-04:00 during the study week)','lookback':'three prior observed daily records; missing lags retained for training-only imputation','features':features,'confidence_intervals':'not estimated: only two independent test participants'}
    predictions=[]
    for task,col,q,op in [('night_quiet_proxy','future_night_quiet',.25,'low'),('day_quiet_proxy','future_day_quiet',.75,'high')]:
        d=daily.loc[consecutive & daily[col].notna()].reset_index(drop=True)
        for seed in [42,11,22,33,44,55]:
            g1=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed)
            tv,te=next(g1.split(d,groups=d.participant_id))
            g2=GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed)
            tr0,va0=next(g2.split(d.iloc[tv],groups=d.participant_id.iloc[tv])); tr=tv[tr0]; va=tv[va0]
            cut=float(d[col].iloc[tr].quantile(q))
            y=(d[col]<=cut if op=='low' else d[col]>=cut).astype(int)
            X=d[features]
            selected_rows=[]
            for name in ['logistic_regression','random_forest','hist_gradient_boosting']:
                if y.iloc[tr].nunique()<2: continue
                p=nh.pipeline(name,features,seed)
                p.fit(X.iloc[tr],y.iloc[tr])
                vp=p.predict_proba(X.iloc[va])[:,1]; tp=p.predict_proba(X.iloc[te])[:,1]
                thresholds=np.linspace(.1,.9,81)
                thr=(float(thresholds[np.argmax([f1_score(y.iloc[va],vp>=t,zero_division=0) for t in thresholds])]) if y.iloc[va].nunique()==2 else .5)
                if y.iloc[te].nunique()==2:
                    m=nh.metrics(y.iloc[te],tp,thr,ci=False)
                else:
                    from sklearn.metrics import brier_score_loss,precision_score,recall_score
                    pred=tp>=thr
                    m={'roc_auc':np.nan,'average_precision':np.nan,'f1':f1_score(y.iloc[te],pred,zero_division=0),'precision':precision_score(y.iloc[te],pred,zero_division=0),'recall':recall_score(y.iloc[te],pred,zero_division=0),'brier':brier_score_loss(y.iloc[te],tp),'threshold':thr,'n_eval':len(te),'n_positive':int(y.iloc[te].sum())}
                m.update(task=task,seed=seed,model_name=name,validation_auc=roc_auc_score(y.iloc[va],vp) if y.iloc[va].nunique()==2 else np.nan)
                rows.append(m); selected_rows.append(m)
                if seed==42:
                    predictions += [{'task':task,'model_name':name,'participant_id':d.participant_id.iloc[ix],'date':str(d.date.iloc[ix]),'y':int(y.iloc[ix]),'probability':float(prob)} for ix,prob in zip(te,tp)]
            if seed==42:
                manifest[task]={'n_total':len(d),'n_train':len(tr),'n_val':len(va),'n_test':len(te),'train_participants':sorted(d.participant_id.iloc[tr].unique().tolist()),'val_participants':sorted(d.participant_id.iloc[va].unique().tolist()),'test_participants':sorted(d.participant_id.iloc[te].unique().tolist()),'training_proxy_cutoff':cut,'n_train_positive':int(y.iloc[tr].sum()),'n_val_positive':int(y.iloc[va].sum()),'n_test_positive':int(y.iloc[te].sum()),'validation_selection':max((r for r in selected_rows if np.isfinite(r['validation_auc'])),key=lambda r:r['validation_auc'],default={}).get('model_name','not possible (one validation outcome class)')}
            print(task,seed,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'all_metrics.csv',index=False)
    pd.DataFrame(rows).query('seed==42').to_csv(OUT/'main_metrics.csv',index=False)
    pd.DataFrame(predictions).to_csv(OUT/'test_predictions.csv',index=False)
    (OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2),flush=True)

if __name__=='__main__': main()
