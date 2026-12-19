"""Execute historical Guardian notebooks only in the independent clean copy."""
from pathlib import Path
import subprocess,sys,json,time,hashlib,os
os.environ["MPLBACKEND"]="Agg"
ROOT=Path(__file__).resolve().parents[3]
W=ROOT/'verification/phase5/local/historical'
OUT=ROOT/'verification/phase5';logs=OUT/'local/notebook_logs';logs.mkdir(exist_ok=True)
items=json.loads((OUT/'historical_notebook_execution.json').read_text(encoding='utf-8')) if (OUT/'historical_notebook_execution.json').exists() else []
items=[x for x in items if x['returncode']==0]
for name in ['01_dataset_exploration','02_data_preparation','03_tfidf_baseline','04_stylometric_features','05_transformer_embeddings','05b_mpnet_embeddings','06_scientific_analysis']:
    if any(x['notebook']==name for x in items):continue
    tick=time.perf_counter()
    with (logs/(name+'.log')).open('w',encoding='utf-8') as log:
        run=subprocess.run([sys.executable,'-B',str(W/'scripts/execute_dataset_notebook.py'),'notebooks/'+name+'.ipynb'],cwd=W,stdout=log,stderr=subprocess.STDOUT)
    items.append({'notebook':name,'returncode':run.returncode,'seconds':time.perf_counter()-tick,'workspace':'isolated historical','encoder_execution':'Existing cache when valid; fresh changed/missing cache entries only'})
    (OUT/'historical_notebook_execution.json').write_text(json.dumps(items,indent=2)+'\n',encoding='utf-8')
    print(name,run.returncode,flush=True)
    if run.returncode:raise RuntimeError('Notebook failed; inspect '+str(logs/(name+'.log')))
