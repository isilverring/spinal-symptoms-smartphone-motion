"""NHANES 2009-2010 spinal symptom classification and sensitivity analyses."""
from pathlib import Path
import json, hashlib, sys, platform
import numpy as np
import pandas as pd
import sklearn, scipy, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, brier_score_loss, roc_curve
from sklearn.calibration import calibration_curve

HERE = Path(__file__).resolve().parent
RAW = HERE / 'nhanes_original'
OUT = HERE / 'nhanes_results'
OUT.mkdir(exist_ok=True)
COV = ['age','sex','bmi','poverty_ratio']
ACT = ['vigorous_work','moderate_work','walk_bicycle','vigorous_recreation','moderate_recreation']
FULL = COV + ['sitting_minutes'] + ACT
N_BOOT = 1000

def dataset():
    tables = {k:pd.read_sas(RAW/f'{k}_F.XPT',format='xport') for k in ['ARQ','PAQ','DEMO','BMX']}
    rawhash = {k:hashlib.sha256((RAW/f'{k}_F.XPT').read_bytes()).hexdigest() for k in tables}
    d=tables['ARQ'].merge(tables['PAQ'],on='SEQN',validate='one_to_one').merge(tables['DEMO'],on='SEQN',validate='one_to_one').merge(tables['BMX'],on='SEQN',validate='one_to_one')
    d=d.loc[d.RIDAGEYR.between(20,69)].copy()
    eligible_count=len(d)
    # Structural questionnaire skips are not item nonresponse. Unknown answers
    # at a selected spinal site (or ARQ010 nonresponse) remain unknown.
    positive = pd.DataFrame({s:d[f'ARQ024{s}'].eq(1) for s in 'ABCD'})
    unknown = pd.DataFrame({s:d[f'ARQ020{s}'].eq(i) & ~d[f'ARQ024{s}'].isin([1,2]) for i,s in enumerate('ABCD',1)})
    lower=positive.sum(axis=1); upper=lower+unknown.sum(axis=1)
    upper.loc[~d.ARQ010.isin([1,2])]=4
    for cutoff,name in [(1,'y'),(2,'y_alt')]:
        d[name]=np.where(lower.ge(cutoff),1,np.where(upper.lt(cutoff),0,np.nan))
    removed=d.loc[d.y.isna(),'SEQN'].astype(int).tolist()
    d=d.dropna(subset=['y']).copy(); d.y=d.y.astype(int)
    rename={'RIDAGEYR':'age','RIAGENDR':'sex','BMXBMI':'bmi','INDFMPIR':'poverty_ratio','PAD680':'sitting_minutes','WTMEC2YR':'survey_weight'}
    rename.update(dict(zip(['PAQ605','PAQ620','PAQ635','PAQ650','PAQ665'],ACT)))
    d=d.rename(columns=rename)
    # PAD680: 7777=refused; 9999=don't know. A value of 7 is valid.
    d['sitting_minutes']=d.sitting_minutes.replace({7777:np.nan,9999:np.nan})
    d['sex']=d.sex.map({1:'male',2:'female'})
    for c in ACT: d[c]=d[c].map({1:1.,2:0.})
    d['age_group']=pd.cut(d.age,[19,39,54,69],labels=['20_39','40_54','55_69']).astype(str)
    keep=['SEQN','y','y_alt','age_group','survey_weight']+FULL
    d=d[keep].reset_index(drop=True)
    d.to_csv(OUT/'dataset.csv',index=False)
    info={'n_merged_adults':eligible_count,'excluded_unknown_primary_outcomes':removed,'n_primary':len(d),'n_positive':int(d.y.sum()),'n_alternative':int(d.y_alt.notna().sum()),'n_alternative_positive':int(d.y_alt.sum()),'raw_sha256':rawhash,'missing_features':d[FULL].isna().sum().to_dict(),'n_sitting_value_7_preserved':int(d.sitting_minutes.eq(7).sum())}
    return d,info

def splits(d,target,seed):
    first=StratifiedShuffleSplit(n_splits=1,test_size=.2,random_state=seed)
    tv,te=next(first.split(d,d[target]))
    second=StratifiedShuffleSplit(n_splits=1,test_size=.25,random_state=seed)
    tr,va=next(second.split(d.iloc[tv],d[target].iloc[tv]))
    return tv[tr],tv[va],te

def pipeline(name,features,seed):
    numeric=[c for c in features if c!='sex']; categorical=[c for c in features if c=='sex']
    prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),numeric),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),categorical)],verbose_feature_names_out=False)
    models={'logistic_regression':lambda:LogisticRegression(max_iter=2000,class_weight='balanced',random_state=seed),'random_forest':lambda:RandomForestClassifier(n_estimators=300,min_samples_leaf=2,class_weight='balanced_subsample',n_jobs=4,random_state=seed),'hist_gradient_boosting':lambda:HistGradientBoostingClassifier(learning_rate=.05,max_depth=4,max_iter=300,random_state=seed)}
    return Pipeline([('preprocess',prep),('model',models[name]())])

def metrics(y,p,t,w=None,ci=True,seed=42):
    y=np.asarray(y); pred=p>=t
    m={'roc_auc':roc_auc_score(y,p,sample_weight=w),'average_precision':average_precision_score(y,p,sample_weight=w),'f1':f1_score(y,pred,sample_weight=w,zero_division=0),'precision':precision_score(y,pred,sample_weight=w,zero_division=0),'recall':recall_score(y,pred,sample_weight=w,zero_division=0),'brier':brier_score_loss(y,p,sample_weight=w),'threshold':t,'n_eval':len(y),'n_positive':int(y.sum())}
    if ci:
        rng=np.random.default_rng(seed); vals=[]
        for _ in range(N_BOOT):
            ix=rng.integers(0,len(y),len(y))
            if len(np.unique(y[ix]))==2: vals.append(roc_auc_score(y[ix],p[ix],sample_weight=None if w is None else w[ix]))
        m['roc_auc_ci_low'],m['roc_auc_ci_high']=np.quantile(vals,[.025,.975]).tolist()
    return m

def run(d,features=FULL,seed=42,target='y',weighted=False,label='main',ci=True):
    d=d.dropna(subset=[target]).reset_index(drop=True)
    tr,va,te=splits(d,target,seed); X=d[features]; y=d[target].astype(int)
    w=d.survey_weight.to_numpy() if weighted else None
    # Normalization changes penalty scale, not relative survey weights.
    wt=None if w is None else w[tr]/w[tr].mean()
    rows=[]; fitted={}; probs={}
    for name in ['logistic_regression','random_forest','hist_gradient_boosting']:
        p=pipeline(name,features,seed)
        p.fit(X.iloc[tr],y.iloc[tr],**({} if wt is None else {'model__sample_weight':wt}))
        vp=p.predict_proba(X.iloc[va])[:,1]
        thresholds=np.linspace(.1,.9,81)
        scores=[f1_score(y.iloc[va],vp>=t,zero_division=0,sample_weight=None if w is None else w[va]) for t in thresholds]
        t=float(thresholds[np.argmax(scores)])
        val_auc=roc_auc_score(y.iloc[va],vp,sample_weight=None if w is None else w[va])
        tp=p.predict_proba(X.iloc[te])[:,1]
        row=metrics(y.iloc[te],tp,t,None if w is None else w[te],ci=ci,seed=seed)
        row.update(model_name=name,validation_auc=val_auc,seed=seed,analysis=label)
        rows.append(row); fitted[name]=p; probs[name]=tp
    selected=max(rows,key=lambda r:r['validation_auc'])['model_name']
    for row in rows: row['validation_selected']=row['model_name']==selected
    pd.DataFrame(rows).to_csv(OUT/f'{label}_metrics.csv',index=False)
    base=float(np.average(y.iloc[tr],weights=None if w is None else w[tr]))
    baseline_brier=brier_score_loss(y.iloc[te],np.full(len(te),base),sample_weight=None if w is None else w[te])
    ctx={'d':d,'test':te,'rows':rows,'selected':selected,'models':fitted,'probs':probs,'training_prevalence':base,'baseline_brier':baseline_brier,'n_train':len(tr),'n_val':len(va),'n_test':len(te),'features':features}
    if label=='main':
        pred=d.iloc[te][['SEQN',target,'sex','age_group']].copy()
        for name in probs: pred[name]=probs[name]
        pred.to_csv(OUT/'test_predictions.csv',index=False)
        pd.DataFrame({'SEQN':d.SEQN,'split':np.where(np.isin(np.arange(len(d)),tr),'train',np.where(np.isin(np.arange(len(d)),va),'validation','test'))}).to_csv(OUT/'split_assignments.csv',index=False)
        for name in ['logistic_regression']:
            model=fitted[name]
            pd.DataFrame({'feature':model.named_steps['preprocess'].get_feature_names_out(),'signed_coefficient':model.named_steps['model'].coef_[0]}).to_csv(OUT/'logistic_coefficients.csv',index=False)
        from make_figures import make_figures
        make_figures(OUT)
    print(f'{label}: selected={selected}',flush=True)
    return ctx

def main():
    d,info=dataset(); mainctx=run(d)
    runs=[]
    for seed in [11,22,33,44,55]: runs+=run(d,seed=seed,label=f'seed_{seed}',ci=False)['rows']
    pd.DataFrame(runs).to_csv(OUT/'robustness_by_seed.csv',index=False)
    summary=pd.DataFrame(runs).groupby('model_name').agg(roc_auc_mean=('roc_auc','mean'),roc_auc_std=('roc_auc','std'),f1_mean=('f1','mean'),brier_mean=('brier','mean')).reset_index()
    summary.to_csv(OUT/'robustness_summary.csv',index=False)
    ablations=[]
    for name,cols in [('covariates_only',COV),('covariates_sitting',COV+['sitting_minutes']),('covariates_activity',COV+ACT)]: ablations+=run(d,features=cols,label=name)['rows']
    ablations+=mainctx['rows']; pd.DataFrame(ablations).to_csv(OUT/'ablation_metrics.csv',index=False)
    altctx=run(d,target='y_alt',label='alternative_label'); wctx=run(d,weighted=True,label='weighted')
    sg=[]; md=mainctx['d'].iloc[mainctx['test']]; name=mainctx['selected']; prob=mainctx['probs'][name]; thr=next(r['threshold'] for r in mainctx['rows'] if r['model_name']==name)
    for c in ['sex','age_group']:
        for value in sorted(md[c].unique()):
            mask=md[c].eq(value).to_numpy(); row=metrics(md.y[mask],prob[mask],thr); row.update(group=c,group_value=value,model_name=name); sg.append(row)
    pd.DataFrame(sg).to_csv(OUT/'subgroup_metrics.csv',index=False)
    info.update({k:mainctx[k] for k in ['selected','training_prevalence','baseline_brier','n_train','n_val','n_test','features']})
    info.update(alternative_selected=altctx['selected'],weighted_selected=wctx['selected'],python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,bootstrap_replicates=N_BOOT)
    (OUT/'run_manifest.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(json.dumps(info,indent=2),flush=True)

if __name__=='__main__': main()
