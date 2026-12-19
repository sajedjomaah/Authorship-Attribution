"""Review every notebook and execute non-training result views in an isolated copy."""
from pathlib import Path
import sys,json,subprocess,os,re,ast,time
ROOT=Path(__file__).resolve().parents[3];W=ROOT/'verification/phase5/local/reuters';out=ROOT/'verification/phase5'
rows=[]
for p in sorted((ROOT/'notebooks').glob('*.ipynb')):
    notebook=json.loads(p.read_text(encoding='utf-8'));code='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='code')
    markdown='\n'.join(''.join(c['source']) for c in notebook['cells'] if c['cell_type']=='markdown')
    rows.append({'notebook':p.name,'code_cells':sum(c['cell_type']=='code' for c in notebook['cells']),'markdown_cells':sum(c['cell_type']=='markdown' for c in notebook['cells']),'explicit_objective':bool(markdown.strip()),'private_absolute_source_path':bool(re.search(r'[A-Za-z]:[\\/](?:Users|Windows)',code)),'execution_scope':'Historical isolated replay' if p.name[:2] in ['01','02','03','04','05','06'] else 'Reviewed; 07/09 not re-executed under no-Reuters-repeat instruction','official_neural_training_guard':('RUN_OFFICIAL_TRAINING = False' in code) if p.name.startswith('08') else 'No automatic official neural training call'})
(out/'notebook_review.json').write_text(json.dumps(rows,indent=2)+'\n',encoding='utf-8')
execution=[]
for name in ['08_minilm_finetuning','10_guardian_neural_results','11_reuters_neural_results','12_content_masking_and_data_size','13_style_topic_and_article_errors','14_uncertainty_and_scientific_synthesis']:
    tick=time.perf_counter();log=out/'local/notebook_logs'/(name+'.log')
    with log.open('w',encoding='utf-8') as stream:run=subprocess.run([sys.executable,'-B',str(W/'scripts/execute_dataset_notebook.py'),'notebooks/'+name+'.ipynb'],cwd=W,env=dict(os.environ,MPLBACKEND='Agg'),stdout=stream,stderr=subprocess.STDOUT)
    execution.append({'notebook':name,'returncode':run.returncode,'seconds':time.perf_counter()-tick,'official_training_executed':False})
    (out/'result_view_execution.json').write_text(json.dumps(execution,indent=2)+'\n',encoding='utf-8');print(name,run.returncode,flush=True)
    if run.returncode:raise RuntimeError('Inspect '+str(log))
