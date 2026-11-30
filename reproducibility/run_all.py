"""Raw-data reconstruction, model fitting and validation."""
from pathlib import Path
import argparse,os,subprocess,sys,json,time,platform

HERE=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--beiwe-archive',type=Path,default=HERE.parent/'reproduction_data/beiwe_2022_raw.zip')
    parser.add_argument('--compile',action='store_true',help='Manuscript table verification, figure generation and PDF compilation.')
    parser.add_argument('--source',type=Path,default=HERE.parent/'source')
    args=parser.parse_args()
    if not args.beiwe_archive.is_file():
        parser.error('Raw sensing archive unavailable. The --beiwe-archive argument specifies data.zip from https://zenodo.org/records/6471045; the complete package contains reproduction_data/beiwe_2022_raw.zip.')
    env=os.environ.copy(); env['OMP_NUM_THREADS']='4'; env['OPENBLAS_NUM_THREADS']='4'; env['BEIWE_ARCHIVE']=str(args.beiwe_archive.resolve())
    began=time.perf_counter()
    tasks=[['reconstruct_sensing.py','--archive',str(args.beiwe_archive.resolve())],['nhanes_analysis.py'],['sensing_analysis.py'],['validate_results.py']]
    if args.compile: tasks.append(['build_submission.py','--source',str(args.source.resolve()),'--compile'])
    for command in tasks: subprocess.run([sys.executable,str(HERE/command[0])]+command[1:],cwd=HERE,env=env,check=True)
    report={'completed_scripts':[t[0] for t in tasks],'status':'success','wall_seconds':time.perf_counter()-began,'python_version':platform.python_version()}
    build=HERE.parent.parent/'build'; build.mkdir(exist_ok=True)
    (build/'end_to_end_run.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__': main()
