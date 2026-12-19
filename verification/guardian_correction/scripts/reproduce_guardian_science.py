"""Independent original-data Guardian scientific replay; no Reuters refits."""
from pathlib import Path
import os,subprocess,sys,json,time,shutil
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[3];W=ROOT/'verification/phase5/local/scientific'
for key in ['A','B']:
    status=json.loads((W/'results/stylometric/run_status.json').read_text())
    validation=pd.read_csv(W/f'results/stylometric/validation_{key}.csv')
    row=validation.loc[validation.C==status['selected_C'][key]].iloc[0]
    p=W/f'results/guardian_correction/main/guardian_{key}/stylometry';p.mkdir(parents=True,exist_ok=True)
    (p/'selection.json').write_text(json.dumps({'selected_C':status['selected_C'][key],'validation_macro_f1':row.macro_f1}),encoding='utf-8')
env=dict(os.environ,NLP_CORRECTION_WORKSPACE=str(W),MPLBACKEND='Agg')
started=time.perf_counter();script=ROOT/'verification/guardian_correction/scripts/refresh_science.py'
for stage in ['pre','post']:
    subprocess.run([sys.executable,'-B',str(script),stage],env=env,cwd=ROOT,check=True)
ref=ROOT/'results/scientific_analysis_phase3';out=W/'results/scientific_analysis_phase3';checks=[]
for relative in ['3A/comparison.csv','3A/prediction_changes.csv','3D/topic_results.csv','3E_format/comparison.csv','3E/selected_cases.csv','3E/case_selection_counts.csv','3E/young_kettle_confusions.csv','3F/confidence_intervals.csv','3F/paired_differences.csv']:
    a=pd.read_csv(ref/relative);b=pd.read_csv(out/relative)
    if 'protocol' in a:a=a.loc[a.protocol.ne('reuters')].reset_index(drop=True);b=b.loc[b.protocol.ne('reuters')].reset_index(drop=True)
    cols=[c for c in a if c in b and c not in ['fit_seconds']]
    # Sorting by non-floating columns handles deliberately different protocol loop ordering.
    sort=[c for c in cols if a[c].dtype==object and c!='top_content_terms']
    if sort:a=a.sort_values(sort).reset_index(drop=True);b=b.sort_values(sort).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[cols],b[cols],check_dtype=False,atol=1e-12,rtol=1e-10)
    checks.append({'table':relative,'rows':len(a),'matches':True})
(ROOT/'verification/phase5/guardian_science_reproduction.json').write_text(json.dumps({'status':'passed','seconds':time.perf_counter()-started,'Guardian_only_repeated':True,'Reuters_reused':True,'checks':checks},indent=2)+'\n',encoding='utf-8')
