"""Audit the proposed public tree without exposing matched text or secrets."""
from pathlib import Path
import json,hashlib,re,csv,subprocess
from pptx import Presentation
import fitz
ROOT=Path(__file__).resolve().parents[3];PUB=ROOT/'verification/phase5/local/public_candidate';OUT=ROOT/'verification/phase5'
# Synchronize only current body-free numerical/verification evidence.
import shutil
for relative in ['results/guardian_authorid_v1/reproducibility.json','deliverables/corrected/numerical_evidence.json','deliverables/corrected/demonstration_guide.md','verification/phase5/final_preservation.json','verification/phase5/scientific_export_verification.json','verification/phase5/linguistic_resource_verification.json','verification/phase5/public_demo_verification.json','verification/phase5/launcher_browser_verification.json','verification/phase5/directory_inventory_after.csv','verification/phase5/inventory_after_summary.json']:
    target=PUB/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/relative,target)
# Remove only newly generated redundant guide binaries from this publication view.
for name in ['demonstration_guide.pdf','demonstration_guide.docx']:
    p=PUB/'deliverables/corrected'/name
    if p.exists():
        assert (PUB.resolve() in p.resolve().parents) and subprocess.run(['git','cat-file','-e','origin/main:deliverables/corrected/'+name],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=0
        p.unlink()
# Remove only excluded overlay copies, preserving every file already in remote history.
prep=json.loads((OUT/'publication_preparation.json').read_text());removed=[]
for row in prep['excluded_files']:
    path=PUB/row['path']
    if path.is_file() and subprocess.run(['git','cat-file','-e','origin/main:'+row['path']],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=0:
        assert PUB.resolve() in path.resolve().parents
        path.unlink();removed.append(row['path'])
(OUT/'public_overlay_cleanup.json').write_text(json.dumps({'removed_excluded_overlay_copies':removed,'original_project_files_deleted':False,'remote_base_files_deleted':False},indent=2)+'\n',encoding='utf-8')
patterns={'github_token':r'gh[pousr]_[A-Za-z0-9]{30,}','aws_access_id':r'AKIA[0-9A-Z]{16}','private_key':r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----','openai_key':r'sk-(?:proj-)?[A-Za-z0-9_-]{40,}'}
needles=[]
for name in ['guardian','reuters']:
    for line in (ROOT/f'data/{name}_prepared/local/primary_document_pool.jsonl').read_text(encoding='utf-8').splitlines():
        row=json.loads(line)
        if len(row['text'])>=1000:needles.append((row['record_id'],row['text'][:1000],json.dumps(row['text'][:1000],ensure_ascii=False)[1:-1]))
speech=json.loads((ROOT/'verification/guardian_correction/current_speech_source.json').read_text());private_paragraphs=[v for key in ['main','emergency'] for v in speech[key] if len(v)>140]
files=[];findings=[];windows_paths=[]
for p in sorted(PUB.rglob('*')):
    if not p.is_file() or p.name=='.git':continue
    relative=p.relative_to(PUB).as_posix();files.append({'path':relative,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    if any(x in p.relative_to(PUB).parts for x in ['local','cache','.deps','source','__pycache__']) or p.suffix in ['.pt','.safetensors','.bin','.zip','.jsonl']:findings.append({'path':relative,'kind':'excluded_runtime_path'})
    if p.name.endswith(('.md','.txt','.py','.json','.csv','.ipynb','.cmd','.ps1')):
        text=p.read_text(encoding='utf-8-sig',errors='replace')
        for kind,pattern in patterns.items():
            if re.search(pattern,text):findings.append({'path':relative,'kind':kind})
        if re.search(r'[A-Za-z]:[\\/]+Users[\\/]+',text):windows_paths.append(relative)
        for rid,needle,escaped in needles:
            if needle in text or escaped in text:findings.append({'path':relative,'kind':'article_1000_character_prefix','record_id':rid})
        for paragraph in private_paragraphs:
            if paragraph in text:findings.append({'path':relative,'kind':'private_speech_paragraph'})
        if p.suffix=='.ipynb':
            nb=json.loads(text);assert all(c.get('outputs',[])==[] and c.get('execution_count') is None for c in nb['cells'] if c['cell_type']=='code')
    if p.name=='main_presentation.pptx':
        deck=Presentation(p);assert len(deck.slides)==10
        for slide in deck.slides:
            if slide.has_notes_slide:assert all(not s.text.strip() for s in slide.notes_slide.shapes if s.has_text_frame)
assert not findings,findings
# Private absolute paths require explicit inspection; values are never printed.
assert not windows_paths,windows_paths
with (OUT/'public_file_inventory.csv').open('w',encoding='utf-8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['path','bytes','sha256']);writer.writeheader();writer.writerows(files)
structure='\n'.join(item['path'] for item in files)+'\n';(OUT/'public_file_tree.txt').write_text(structure,encoding='utf-8')
summary={'status':'passed','public_files':len(files),'public_bytes':sum(f['bytes'] for f in files),'largest_files':sorted(files,key=lambda f:f['bytes'],reverse=True)[:15],'secret_pattern_findings':0,'article_prefix_findings':0,'private_speech_findings':0,'private_absolute_path_findings':0,'all_notebook_outputs_clear':True,'main_slide_notes_clear':True,'backup_and_personal_materials_excluded':True,'limitations':'Pattern checks do not establish dataset usage rights or guarantee detection of every partial excerpt/secret. Existing origin/main history was separately inspected and is not rewritten.','no_zip':True,'no_push':True}
(OUT/'public_content_verification.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in summary.items() if k!='largest_files'}))
