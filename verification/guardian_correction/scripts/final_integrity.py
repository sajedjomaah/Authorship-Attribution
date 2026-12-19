"""Final preservation checks and complete post-cleanup filesystem inventory."""
from pathlib import Path
import os,json,hashlib,datetime,csv,importlib.metadata
import pandas as pd
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'verification/phase5'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
start=json.loads((ROOT/'.git/phase5_start.json').read_text(encoding='utf-8-sig'));reference=ROOT/'verification/phase5/local/reference'
reference_errors=[name for name,digest in start['tracked_sha256'].items() if not (reference/name).is_file() or sha(reference/name)!=digest]
local_errors=[name for name,digest in start['protected_local_artifacts'].items() if not (ROOT/name).is_file() or sha(ROOT/name)!=digest]
protected=json.loads((ROOT/'.git/phase4_protected.json').read_text(encoding='utf-8-sig'));allowed=set(protected['intentional_modification_allowlist'])
original_errors=[name for name,digest in protected['files'].items() if name not in allowed and (not (ROOT/name).is_file() or sha(ROOT/name)!=digest)]
modified=[name for name,digest in start['tracked_sha256'].items() if not (ROOT/name).is_file() or sha(ROOT/name)!=digest]
assert not reference_errors and not local_errors and not original_errors,(reference_errors,local_errors,original_errors)
assert all(name=='README.md' or name.startswith('demo/') for name in modified),modified
old_checkpoints=[p for p in (ROOT/'results/minilm_finetuning').rglob('best_checkpoint.pt')];new_checkpoints=[p for p in (ROOT/'results/guardian_authorid_v1/neural').rglob('best_checkpoint.pt')]
assert len(old_checkpoints)==15 and len(new_checkpoints)==6
# Every original dataset/source/result checkpoint in protected snapshots remains exact.
report={'status':'passed','original_approved_tracked_versions_preserved':len(start['tracked_sha256']),'protected_local_hashes_unchanged':len(start['protected_local_artifacts']),'protected_original_tracked_unchanged':len(protected['files'])-len(allowed),'original_checkpoints':15,'corrected_checkpoints':6,'intentional_current_entrypoint_updates':modified,'original_data_results_and_final_presentations_unchanged':True,'preservation_mismatches':[]}
(OUT/'final_preservation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
rows=[];errors=[]
for directory,dirs,files in os.walk(ROOT,followlinks=False):
    for name in files:
        p=Path(directory)/name
        try:rows.append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size})
        except OSError as e:errors.append({'path':str(p.relative_to(ROOT)),'error':str(e)})
frame=pd.DataFrame(rows);frame.to_csv(OUT/'local/inventory_after.csv',index=False)
frame.assign(directory=frame.path.str.split('/').str[0]).groupby('directory').agg(files=('path','size'),bytes=('bytes','sum')).reset_index().to_csv(OUT/'directory_inventory_after.csv',index=False)
summary={'files':len(frame),'bytes':int(frame.bytes.sum()),'metadata_read_errors':errors,'includes_clean_environment_and_independent_verification_copies':True,'scope':'Entire workspace including .git and ignored runtime directories; byte counts are logical file sizes','verification_files':int(frame.path.str.startswith('verification/').sum()),'verification_bytes':int(frame.loc[frame.path.str.startswith('verification/'),'bytes'].sum())}
(OUT/'inventory_after_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
config={'data_version':'guardian-authorid-v1','pool_sha256':sha(ROOT/'data/guardian_prepared_authorid_v1/local/primary_document_pool.jsonl'),'software_versions':{n:importlib.metadata.version(n) for n in ['numpy','pandas','scikit-learn','torch','transformers','streamlit','nltk','nbformat']},'original_source_hashes_preserved':True,'Guardian_seed':42,'C_candidates':[0.1,1,10],'neural_matrix':{'protocols':['A','B'],'modes':['frozen','partial','full'],'seeds':[42]},'Reuters_retrained':False,'historical_MPNet_retrained':False,'checkpoint_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in new_checkpoints}}
(ROOT/'results/guardian_authorid_v1/reproducibility.json').write_text(json.dumps(config,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'preservation':report,'workspace_inventory':summary}))
