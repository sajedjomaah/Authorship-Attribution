"""Dry-run publication inventories and size estimates; never creates a ZIP or publishes."""
from pathlib import Path
import json,subprocess,zlib,hashlib
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'deliverables/final'

def estimate(path):
    data=path.read_bytes();action='include unchanged'
    if path.suffix=='.ipynb':
        notebook=json.loads(data)
        for cell in notebook['cells']:
            if cell['cell_type']=='code':cell['outputs']=[];cell['execution_count']=None
        data=(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n').encode();action='clear code outputs in future publication/submission copy only'
    return len(data),len(zlib.compress(data,6))+len(str(path.relative_to(ROOT)).encode())*2+76,action

def main():
    tracked=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    extra=subprocess.check_output(['git','ls-files','--others','--exclude-standard','-z'],cwd=ROOT).decode().split('\0')
    candidates=set(x for x in tracked+extra if x)
    small_models=list((ROOT/'results/reuters_baselines').rglob('*.joblib'))
    candidates.update(str(p.relative_to(ROOT)).replace('\\','/') for p in small_models)
    rows=[]
    for name in sorted(candidates):
        p=ROOT/name
        if not p.is_file():continue
        reason='';parts=p.relative_to(ROOT).parts
        if any(t in parts for t in ['local','cache','.deps','__pycache__','.git']):reason='Local-only text/cache/dependency/temp directory'
        elif any(t.startswith('.venv') for t in parts) or name.startswith('models/'):reason='Environment or large pretrained weights'
        elif p.suffix in ['.pt','.safetensors','.bin','.zip','.pyc']:reason='Weights/archive/generated binary excluded'
        elif name.startswith('reports/final/') and p.suffix in ['.pdf','.docx','.png','.jpg']:reason='Redundant historical report binary;preserve complete local original'
        elif '/qa/' in name and p.suffix in ['.jpg','.png']:reason='Redundant QA preview;keep locally with verification metadata'
        elif p.suffix=='.joblib' and p not in small_models:reason='Nonessential fitted analysis artifact;preserve locally'
        if reason:rows.append(dict(path=name,local_bytes=p.stat().st_size,proposed_bytes=0,estimated_compressed_bytes=0,github=False,submission=False,action=reason));continue
        size,compressed,action=estimate(p)
        rows.append(dict(path=name,local_bytes=p.stat().st_size,proposed_bytes=size,estimated_compressed_bytes=compressed,github=True,submission=True,action=action))
    df=pd.DataFrame(rows);df.to_csv(OUT/'proposed_file_inventory.csv',index=False)
    totals={}
    for scope in ['github','submission']:
        chosen=df[df[scope]];totals[scope]=dict(files=len(chosen),uncompressed_bytes=int(chosen.proposed_bytes.sum()),estimated_zip_bytes=int(chosen.estimated_compressed_bytes.sum())+22,notebook_outputs_cleared_in_future_copies=True)
    (OUT/'proposed_sizes.json').write_text(json.dumps(totals,indent=2)+'\n',encoding='utf-8')
    lines=['# Publication and university submission plan — dry run only','',
    'No ZIP is constructed and no GitHub action is performed. These estimates use per-file deflate sizes plus approximate ZIP headers in memory; final metadata/compression can differ. Phase5 must review the exact contents,clear notebook outputs only in distribution copies and test extraction. Complete local evidence remains unchanged. Both proposed scopes contain runnable source/notebook cells,all numerical official/scientific results,metadata/manifests,configs,dependencies,tests,essential result figures,demo and final presentation/speech/Q&A/guides. HistoricalMPNet code/results remain archival,not part of the main comparison. Small trusted Reuters LR/vectorizer objects are proposed for practical live inference;do not load arbitrary untrusted pickle/joblib files. Large encoder/fine-tuned weights are not bundled.','',
    '## Three scopes','',
    '- Complete local research:all source text pools,all15neural checkpoints,original caches,environments,reports and verification renders. Nothing is deleted.',
    '- Proposed GitHub:source,metadata,results and final materials;no bodies,weights,caches,environments or redundant report binaries. Notebook code outputs are cleared in future copies to avoid article previews/large binaries. Original executed notebooks stay preserved in local history.',
    '- Proposed university ZIP:same reproducible evidence and presentation/demo materials,with authorized data/model acquisition instructions and saved fallback;no unnecessary heavy artifacts. A working live demo on the current local machine does not imply that missing fine-tuned weights accompany this ZIP.','']
    for scope,v in totals.items():lines.append(f'- {scope}: {v["files"]} proposed files; {v["uncompressed_bytes"]/1048576:.2f}MiB uncompressed; estimated ZIP {v["estimated_zip_bytes"]/1048576:.2f}MiB.')
    lines+=['','## Exclusions and redundancy','',
    'Exclude original archives and raw/recovered/prepared/masked article bodies;models/;all15best_checkpoint.pt files;embedding NPZ caches;scientific local tagger resources;virtual environments;UI/renderer dependency overlays;browser profiles;bytecode;temporary files;credentials;redundant per-slide renders/contact sheets;historical reportPDF/DOCX/figure duplicates. Metadata,masking rates,per-author features,predictions,confusions,ablation/curve tables and source implementations remain.','',
    'See proposed_file_inventory.csv for each candidate decision. Ignored local directories are excluded by category and deliberately not added to Git. PretrainedMiniLM is separately downloadable at the exact revision. Fine-tuned checkpoints must be transferred through an approved local channel or reproduced in an isolated workspace with preserved settings,not silently replaced.','',
    'Publication is pending Phase5:secret/body-output review,notebook-copy clearing,isolated execution,exact package size/checksum and existing-remote review. Proposed scopes are not guarantees of licensing clearance or clean-machine reproducibility. The final universityZIP and GitHub push require the next approval.']
    (OUT/'publication_plan.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(totals))

if __name__=='__main__':main()
