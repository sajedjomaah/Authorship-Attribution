"""Create independent verification copies; never hard-link mutable scientific files."""
from pathlib import Path
import json,shutil,subprocess,sys,time,venv
ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'verification/phase5';LOCAL=BASE/'local'
LOCAL.mkdir(parents=True,exist_ok=True)
REFERENCE=LOCAL/'reference'
if REFERENCE.exists():raise FileExistsError('Preserve the existing verification workspace.')
REFERENCE.mkdir()
paths=[p for p in subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0') if p]
for name in paths:
 target=REFERENCE/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
print('Tracked reference copied',len(paths),flush=True)
runtime=['models','audits/guardian/source','audits/reuters_c50/source','data/guardian_prepared/local','data/reuters_prepared/local','results/transformer_embeddings/cache','results/mpnet_embeddings/cache','results/reuters_baselines','results/scientific_analysis_phase3/cache','results/scientific_analysis_phase3/local/nltk_data']
for name in runtime:
 source=ROOT/name
 if source.exists():
  shutil.copytree(source,REFERENCE/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('.hub','.cache','__pycache__'))
  print('Runtime copied',name,flush=True)
for source in (ROOT/'results/minilm_finetuning').rglob('best_checkpoint.pt'):
 target=REFERENCE/source.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
print('All15checkpoint copies prepared',flush=True)
for name in ['historical','reuters','scientific']:
 destination=LOCAL/name
 shutil.copytree(REFERENCE,destination)
 print('Independent copy prepared',name,flush=True)
# The scientific run is replayed at its original approved source checkpoint for
# chronological provenance guards,not against rewritten final documentation.
science=LOCAL/'scientific'
old_readme=subprocess.check_output(['git','show','2675cc1:README.md'],cwd=ROOT)
(science/'README.md').write_bytes(old_readme)
subprocess.run(['git','init','-q',str(science)],check=True)
for name in ['phase3_reference.json','phase3_start.json']:
 shutil.copy2(ROOT/'.git'/name,science/'.git'/name)
# All source modules/notebooks are unchanged between this checkpoint and Phase4.
subprocess.run(['git','-C',str(science),'add','--all'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
subprocess.run(['git','-C',str(science),'-c','user.name=Local verification','-c','user.email=verification@localhost','commit','-q','-m','Isolated approved scientific sources'],check=True)
# Keep the original completed scientific outputs as reference in the reference copy.
# A fresh output tree contains only the fixed protocol,NLP resources and reusable
# already-verified variant embedding cache. No model or selection results survive.
output=science/'results/scientific_analysis_phase3';previous=science/'reference_scientific_outputs'
output.rename(previous);output.mkdir()
for name in ['protocol_freeze.json','.gitignore']:
 shutil.copy2(previous/name,output/name)
for name in ['cache','local']:
 if (previous/name).exists():shutil.copytree(previous/name,output/name)
print('Fresh scientific output tree prepared,with explicitly cached variant vectors',flush=True)
ENV=LOCAL/'venv'
venv.EnvBuilder(with_pip=True,system_site_packages=False).create(ENV)
print('CLEAN_ENV_CREATED',ENV,flush=True)
(BASE/'workspace_setup.json').write_text(json.dumps(dict(approved_commit='e5406d80b72e78ddf2e239b3fb0453cc7a8c2516',copies=['reference','historical','reuters','scientific'],mutable_files_hardlinked=False,system_site_packages=False,runtime_assets_copied=True,scientific_variant_embeddings='Existing verified cache,not fresh inference',clean_environment='local/venv'),indent=2)+'\n',encoding='utf-8')
