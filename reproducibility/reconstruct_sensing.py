"""Phone-motion proxy reconstruction from the public 2022 raw release.

Accelerometer samples are summarized by hour using a dimensionless magnitude
coefficient of variation, recorded-minute coverage and local study dates.
"""
from pathlib import Path
import argparse,collections,hashlib,json,zipfile,time
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
EXPECTED_MD5='023bd3ba4f4da4a8ad09ebeb4c2f89af'
ZONE='America/New_York'
START='2022-03-21'; END='2022-03-28'
MIN_SAMPLES=50; MIN_RECORDED_MINUTES=5

def file_hash(path,algorithm='md5'):
    h=hashlib.new(algorithm)
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()

def reconstruct(archive,output=None):
    archive=Path(archive); output=Path(output or HERE/'sensing_input'); output.mkdir(parents=True,exist_ok=True)
    assert file_hash(archive)==EXPECTED_MD5,'Raw archive differs from the published Zenodo checksum.'
    totals={}; files=0; raw_rows=0; valid_rows=0; began=time.perf_counter()
    with zipfile.ZipFile(archive) as z:
        members=sorted(n for n in z.namelist() if n.startswith('data/') and '/accelerometer/' in n and n.endswith('.csv'))
        for member in members:
            pid=member.split('/')[1]; files+=1
            with z.open(member) as f:
                for chunk in pd.read_csv(f,usecols=['timestamp','x','y','z'],chunksize=200000):
                    raw_rows+=len(chunk)
                    for c in chunk.columns: chunk[c]=pd.to_numeric(chunk[c],errors='coerce')
                    finite=np.isfinite(chunk[['timestamp','x','y','z']]).all(axis=1)
                    chunk=chunk.loc[finite]
                    ts=pd.to_datetime(chunk.timestamp,unit='ms',utc=True,errors='coerce')
                    keep=ts.notna(); chunk=chunk.loc[keep]; ts=ts.loc[keep]
                    norm=np.sqrt(np.square(chunk[['x','y','z']].to_numpy(dtype=np.float64)).sum(axis=1))
                    # Nanosecond normalization handles pandas timestamps that
                    # retain millisecond or microsecond resolution.
                    frame=pd.DataFrame({'hour':ts.dt.floor('h').dt.as_unit('ns').astype('int64').to_numpy(),'minute':ts.dt.floor('min').dt.as_unit('ns').astype('int64').to_numpy(),'norm':norm})
                    valid_rows+=len(frame)
                    for hour,g in frame.groupby('hour',sort=False):
                        key=(pid,int(hour)); a=totals.setdefault(key,{'n':0,'sum':0.,'sum_sq':0.,'minutes':set(),'files':set()})
                        a['n']+=len(g); a['sum']+=float(g.norm.sum()); a['sum_sq']+=float(np.square(g.norm.to_numpy()).sum())
                        a['minutes'].update(g.minute.tolist()); a['files'].add(member)
            if files%100==0: print(f'Accelerometer files processed: {files}/{len(members)}',flush=True)
    rows=[]; discarded=collections.Counter()
    for (pid,hour),a in sorted(totals.items()):
        stamp=pd.Timestamp(hour,tz='UTC'); local=stamp.tz_convert(ZONE)
        if not START<=str(local.date())<=END: discarded['outside_local_study_dates']+=1; continue
        if a['n']<MIN_SAMPLES or len(a['minutes'])<MIN_RECORDED_MINUTES: discarded['insufficient_sample_coverage']+=1; continue
        mean=a['sum']/a['n']; var=max(0.,a['sum_sq']/a['n']-mean**2)
        if mean<=0: discarded['nonpositive_mean_acceleration_norm']+=1; continue
        cv=float(np.sqrt(var)/mean)
        rows.append({'participant_id':pid,'timestamp':stamp.isoformat(),'movement_index':cv,'quiet_proxy':1/(1+cv),'accelerometer_samples':a['n'],'observed_minutes':len(a['minutes']),'source_files':'|'.join(sorted(a['files']))})
    assert rows,'No eligible hourly records: check timestamp units and coverage rules.'
    frame=pd.DataFrame(rows); frame.to_csv(output/'beiwe_hourly_proxy.csv',index=False,float_format='%.12g')
    info={'source_doi':'10.5281/zenodo.6471045','raw_archive_md5':EXPECTED_MD5,'raw_archive_bytes':archive.stat().st_size,'transform':'accelerometer norm coefficient of variation and phone-quiescence transformation','accelerometer_files_processed':files,'raw_rows_read':raw_rows,'finite_rows_used':valid_rows,'timezone':ZONE,'utc_offset_during_study':'-04:00','local_study_dates':[START,END],'hour_coverage_minimum_samples':MIN_SAMPLES,'hour_coverage_minimum_recorded_minutes':MIN_RECORDED_MINUTES,'motion_formula':'sqrt(E[norm(a)^2]-E[norm(a)]^2)/E[norm(a)]','quiet_formula':'1/(1+movement_index)','clinical_validation':False,'hourly_rows':len(frame),'participants':sorted(frame.participant_id.unique().tolist()),'discarded_hours':dict(discarded),'hourly_output_sha256':file_hash(output/'beiwe_hourly_proxy.csv','sha256'),'wall_seconds':time.perf_counter()-began}
    (output/'conversion_manifest.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(json.dumps(info,indent=2),flush=True)
    return frame,info

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True,help='Verified data.zip from Zenodo record 6471045')
    parser.add_argument('--output',type=Path,default=HERE/'sensing_input')
    args=parser.parse_args(); reconstruct(args.archive,args.output)
