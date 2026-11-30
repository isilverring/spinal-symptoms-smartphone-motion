"""Manuscript table verification, figure synchronization and PDF compilation."""
from pathlib import Path
import argparse,json,re,shutil,subprocess
import pandas as pd

HERE=Path(__file__).resolve().parent
NAMES={'logistic_regression':'Logistic regression','random_forest':'Random forest','hist_gradient_boosting':'Hist. grad. boosting'}

def verify_tables(source):
    text=(source/'manuscript.tex').read_text(encoding='utf-8')
    def block(label): return text.split('\\label{'+label+'}',1)[1].split(r'\end{tabular*}',1)[0]
    def model_values(label,name,occurrence=0):
        lines=[s for s in block(label).splitlines() if s.startswith(NAMES[name]+' &')]
        return re.findall(r'\d\.\d{3}',lines[occurrence])
    def check(label,df,cols,interval=False,occurrence=0):
        for _,r in df.iterrows():
            expected=[f'{r[c]:.3f}' for c in cols]
            if interval: expected[1:1]=[f'{r.roc_auc_ci_low:.3f}',f'{r.roc_auc_ci_high:.3f}']
            assert model_values(label,r.model_name,occurrence)==expected,(label,r.model_name)
    nh=HERE/'nhanes_results'; sensing=HERE/'sensing_results'
    check('tab:main_results',pd.read_csv(nh/'main_metrics.csv'),['roc_auc','f1','precision','recall','brier'],True)
    check('tab:robustness',pd.read_csv(nh/'robustness_summary.csv'),['roc_auc_mean','roc_auc_std','f1_mean','brier_mean'])
    check('tab:sensitivity',pd.read_csv(nh/'alternative_label_metrics.csv'),['validation_auc','roc_auc','f1','brier'])
    check('tab:sensitivity',pd.read_csv(nh/'weighted_metrics.csv'),['validation_auc','roc_auc','f1','brier'],occurrence=1)
    for i,task in enumerate(['night_quiet_proxy','day_quiet_proxy']):
        df=pd.read_csv(sensing/'main_metrics.csv'); check('tab:sensing',df.loc[df.task.eq(task)],['roc_auc','f1','precision','recall','brier'],occurrence=i)
    ab=pd.read_csv(nh/'ablation_metrics.csv').query("model_name=='logistic_regression'")
    labels={'covariates_only':'Covariates only','covariates_sitting':'Covariates + sitting','covariates_activity':'Covariates + activity','main':'All features'}
    for _,r in ab.iterrows():
        line=next(s for s in block('tab:ablation').splitlines() if s.startswith(labels[r.analysis]+' &'))
        assert re.findall(r'\d\.\d{3}',line)==[f'{r[c]:.3f}' for c in ['roc_auc','f1','brier']]
    labels={'female':'Female','male':'Male','20_39':'Age 20--39','40_54':'Age 40--54','55_69':'Age 55--69'}
    for _,r in pd.read_csv(nh/'subgroup_metrics.csv').iterrows():
        line=next(s for s in block('tab:subgroups').splitlines() if s.startswith(labels[r.group_value]+' &'))
        cells=[s.strip() for s in line.split('&')]
        assert cells[1:3]==[str(int(r.n_eval)),str(int(r.n_positive))]
        assert re.findall(r'\d\.\d{3}',line)==[f'{r[c]:.3f}' for c in ['roc_auc','roc_auc_ci_low','roc_auc_ci_high','brier']]
    coefficient_labels={'age': 'Age (years)',
     'bmi': 'Body mass index',
     'poverty_ratio': 'Poverty-income ratio',
     'sitting_minutes': 'Daily sitting time',
     'vigorous_work': 'Vigorous work activity',
     'moderate_work': 'Moderate work activity',
     'walk_bicycle': 'Walking or cycling for transport',
     'vigorous_recreation': 'Vigorous recreational activity',
     'moderate_recreation': 'Moderate recreational activity',
     'sex_female': 'Female sex indicator',
     'sex_male': 'Male sex indicator'}
    for _,r in pd.read_csv(nh/'logistic_coefficients.csv').iterrows():
        line=next(s for s in block('tab:coefficients').splitlines() if s.startswith(coefficient_labels[r.feature]+' &'))
        assert re.search(r'(?<!\w)-?\d\.\d{3}',line).group()==f'{r.signed_coefficient:.3f}'
    pre,bib=text.split(r'\begin{thebibliography}',1); order=[]
    for c in re.findall(r'\\cite\{([^}]+)\}',pre):
        for k in c.split(','):
            if k not in order: order.append(k)
    assert order==re.findall(r'\\bibitem\{([^}]+)\}',bib)
    refs=set(re.findall(r'\\ref\{([^}]+)\}',text)); labels=set(re.findall(r'\\label\{([^}]+)\}',text))
    assert refs<=labels and {k for k in labels if k.startswith(('fig:','tab:'))}<=refs
    for f in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',text): assert (source/f).is_file(),f
    return {'all_numerical_result_tables_match_csv':True,'citation_order_and_cross_references':True,'graphics_complete':True}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=HERE.parent/'source')
    parser.add_argument('--compile',action='store_true')
    args=parser.parse_args(); source=args.source.resolve()
    if not (source/'manuscript.tex').is_file(): parser.error('Manuscript source unavailable: manuscript.tex is required at the --source path.')
    from make_figures import make_figures
    make_figures(HERE/'nhanes_results')
    build=HERE.parent.parent/'build'
    if args.compile:
        exe=shutil.which('pdflatex')
        if not exe: parser.error('pdfLaTeX is required to rebuild the PDF; numerical analyses do not require TeX.')
        build.mkdir(exist_ok=True)
        diagram=subprocess.run([exe,'-interaction=nonstopmode','-halt-on-error',f'-output-directory={build}','figure1.tex'],cwd=source,capture_output=True,text=True)
        if diagram.returncode: raise RuntimeError(diagram.stdout[-5000:])
        shutil.copy2(build/'figure1.pdf',source/'figure1.pdf')
    shutil.copy2(HERE/'nhanes_results/roc.png',source/'figure2a.png')
    shutil.copy2(HERE/'nhanes_results/calibration.png',source/'figure2b.png')
    report=verify_tables(source)
    if args.compile:
        for _ in range(3):
            result=subprocess.run([exe,'-interaction=nonstopmode','-halt-on-error',f'-output-directory={build}','manuscript.tex'],cwd=source,capture_output=True,text=True)
            if result.returncode: raise RuntimeError(result.stdout[-5000:])
        log=(build/'manuscript.log').read_text(errors='replace')
        assert not any(w in log for w in ['Overfull','undefined references','LaTeX Error','LaTeX Warning:','LaTeX Font Warning:'])
        shutil.copy2(build/'manuscript.pdf',source.parent/'manuscript.pdf')
        report['pdf_compile']='success'
    build.mkdir(exist_ok=True)
    (build/'manuscript_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))

if __name__=='__main__': main()
