"""Prepare the separate publication view; never push or create an archive."""
from pathlib import Path
import subprocess,json,hashlib,shutil
from pptx import Presentation
ROOT=Path(__file__).resolve().parents[3];DEST=ROOT/'verification/phase5/local/public_candidate'
assert (DEST/'.git').is_file()
reference=json.loads((ROOT/'tests/reference_artifacts.json').read_text(encoding='utf-8'))
paths=set(x for cmd in [['git','ls-files','-z'],['git','ls-files','--others','--exclude-standard','-z']] for x in subprocess.check_output(cmd,cwd=ROOT).decode().split('\0') if x)
paths.update(p.relative_to(ROOT).as_posix() for p in (ROOT/'results/reuters_baselines').rglob('*.joblib'))
excluded=[];included=[];modified={};original_outputs={}
private_stems=['backup_presentation','main_speech','emergency_speech','speaker_notes','professor_qa','timing_guide','speech_timing','rubric_compliance','current_speech_source']
def reason(name):
    parts=Path(name).parts
    if any(x.startswith('.venv') for x in parts) or parts[0]=='models':return 'Local environments or pretrained weights'
    if any(x in parts for x in ['local','cache','.deps','__pycache__','source','.git','qa']):return 'Local text/runtime/cache/source/QA asset'
    if name.endswith(('.pt','.safetensors','.bin','.pyc','.zip','.jsonl','.log')):return 'Weights, bytecode, archives or article pools'
    if parts[:2]==('deliverables','corrected') and Path(name).stem=='demonstration_guide' and Path(name).suffix!='.md':return 'Redundant guide binary; Markdown retained publicly'
    if parts[:2]==('deliverables','final'):return 'Historical/private preparation directory retained locally'
    if parts[:2]==('deliverables','corrected') and Path(name).stem not in ['main_presentation','demonstration_guide','README','verification','official_results','numerical_evidence','deck_structure','confusion_guardian_a','confusion_reuters']:return 'Personal preparation or redundant local material'
    if any(stem in Path(name).stem for stem in private_stems):return 'Personal preparation material'
    if name in ['scripts/build_final_deliverables.py','scripts/verify_final_deliverables.py','scripts/export_final_presentations.ps1','verification/guardian_correction/scripts/build_corrected_deliverables.py','verification/guardian_correction/scripts/verify_current_deliverables.py']:return 'Local preparation implementation or private speech source'
    if name.startswith('reports/final/') and Path(name).suffix in ['.docx','.pdf','.png','.jpg']:return 'Redundant historical report binary; existing public base files preserved'
    if name.startswith('verification/') and Path(name).name in ['exact_duplicate_groups.csv','safe_cleanup_removed.csv','source_reference_review.csv','largest_files_before.csv','artifact_hashes.json']:return 'Verbose local-machine inventory'
    return ''
for name in sorted(paths):
    source=ROOT/name
    if not source.is_file():continue
    why=reason(name)
    if why:excluded.append({'path':name,'bytes':source.stat().st_size,'reason':why});continue
    target=DEST/name;target.parent.mkdir(parents=True,exist_ok=True)
    if source.suffix=='.ipynb':
        nb=json.loads(source.read_text(encoding='utf-8'));values=[{'outputs':c.get('outputs'),'execution_count':c.get('execution_count')} for c in nb['cells']]
        original_outputs[source.name]=hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()
        for cell in nb['cells']:
            if cell['cell_type']=='code':cell['outputs']=[];cell['execution_count']=None
        target.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8');modified[name]=hashlib.sha256(target.read_bytes()).hexdigest()
    else:shutil.copy2(source,target)
    included.append(name)
main=DEST/'deliverables/corrected/main_presentation.pptx';deck=Presentation(main)
for slide in deck.slides:
    if slide.has_notes_slide:
        for shape in slide.notes_slide.shapes:
            if shape.has_text_frame:shape.text_frame.clear()
deck.save(main)
(DEST/'deliverables/corrected/README.md').write_text('# Main presentation and demonstration\n\nThe ten-slide main presentation and PDF use the corrected Guardian benchmark and unchanged Reuters evidence. The demonstration is separate; use demo/Launch_Demo.cmd and demonstration_guide.md. Backup slides, speeches and personal Q&A remain local. Identity placeholders and rehearsal remain student responsibilities.\n',encoding='utf-8')
readme=DEST/'README.md';text=readme.read_text(encoding='utf-8')
text=text.replace('current ten-slide presentation, backup slides, timed speech, technical Q&A and rubric evidence. Personal materials remain local and are excluded from the publication copy.','public ten-slide presentation and demonstration guide. Personal preparation materials are excluded.')
text=text.replace('- [Phase 5 verification checklist](deliverables/corrected/phase5_checklist.md).','- [Current verification scope](docs/FINAL_VERIFICATION.md).')
text=text.replace('[Project map](deliverables/corrected/project_map.md)','The repository map below').replace('[precise Phase5 checklist](deliverables/corrected/phase5_checklist.md)','[current verification guide](docs/FINAL_VERIFICATION.md)')
text=text.replace('deliverables/corrected/    current main/backup decks,speech,Q&A,rubric; final/ preserves originals','deliverables/corrected/    public main presentation and demonstration guide');readme.write_text(text,encoding='utf-8')
test=DEST/'tests/test_regression.py';text=test.read_text(encoding='utf-8')
text=text.replace('METHODS = [','PUBLICATION = json.loads((ROOT / "PUBLICATION_VIEW.json").read_text(encoding="utf-8"))\nMETHODS = [',1)
text=text.replace('for name, expected in REFERENCE["notebook_outputs"].items():','for name, expected in REFERENCE["notebook_outputs"].items():\n            expected = PUBLICATION["notebook_output_sha256"].get(name, expected)')
text=text.replace('self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected, relative)','expected = PUBLICATION["view_artifact_sha256"].get(relative, expected)\n            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected, relative)')
text=text.replace('scientific_missing = [p for p in missing if not p.startswith(','scientific_missing = [p for p in missing if p not in PUBLICATION["excluded_historical_artifacts"] and not p.startswith(');test.write_text(text,encoding='utf-8')
test=DEST/'tests/test_phase3_science.py';text=test.read_text(encoding='utf-8').replace('class ScientificTests(unittest.TestCase):','@unittest.skipUnless((Path(__file__).resolve().parents[1]/"results/scientific_analysis_phase3/local/nltk_data/taggers/averaged_perceptron_tagger_eng").is_dir(), "Scientific NLP assets absent in publication view")\nclass ScientificTests(unittest.TestCase):');test.write_text(text,encoding='utf-8')
for filename,method,asset in [('test_minilm_finetuning.py','test_fixed_protocols_labels_and_no_official_test_in_development','data/guardian_prepared/local/primary_document_pool.jsonl'),('test_reuters_neural.py','test_cache_identity_and_norm_and_reject_changed_text','results/reuters_baselines/minilm/cache/document_embeddings.npz')]:
    test=DEST/'tests'/filename;value=test.read_text(encoding='utf-8')
    value=value.replace('    def '+method+'(', '    @unittest.skipUnless((ROOT/'+repr(asset)+').is_file(), "Authorized local pool/cache absent in publication view")\n    def '+method+'(')
    test.write_text(value,encoding='utf-8')
outputs={}
for path in (DEST/'notebooks').glob('*.ipynb'):
    nb=json.loads(path.read_text(encoding='utf-8'));values=[{'outputs':c.get('outputs'),'execution_count':c.get('execution_count')} for c in nb['cells']];outputs[path.name]=hashlib.sha256(json.dumps(values,sort_keys=True).encode()).hexdigest()
redactions={}
def redact(value):
    if isinstance(value,str):
        for prefix,label in [(str(ROOT),'<PROJECT_ROOT>'),(ROOT.as_posix(),'<PROJECT_ROOT>'),(str(Path.home()),'<USER_HOME>'),(Path.home().as_posix(),'<USER_HOME>')]:value=value.replace(prefix,label)
        return value
    if isinstance(value,list):return [redact(v) for v in value]
    if isinstance(value,dict):return {k:redact(v) for k,v in value.items()}
    return value
name='audits/reuters_c50/environment_verification.json';path=DEST/name
original=hashlib.sha256((ROOT/name).read_bytes()).hexdigest();value=json.loads(path.read_text(encoding='utf-8'));path.write_text(json.dumps(redact(value),indent=2)+'\n',encoding='utf-8')
redactions[name]={'original_sha256':original,'public_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'transformation':'Local absolute interpreter/user paths replaced by placeholders; original record preserved locally'}
view={'redacted_metadata':redactions,'base_commit':subprocess.check_output(['git','rev-parse','origin/main'],cwd=ROOT,text=True).strip(),'status':'local_publication_view_not_pushed','notebook_outputs_cleared':True,'original_executed_outputs_preserved_locally':True,'notebook_output_sha256':outputs,'original_notebook_output_sha256':original_outputs,'view_artifact_sha256':modified,'excluded_historical_artifacts':[name for name in reference['artifact_sha256'] if not (DEST/name).is_file()],'publication_only_test_adjustments':'Expected hashes follow the explicit sanitized view. All notebook sources stay unchanged. Missing NLP assets are explicit skips. Original local tests are unmodified.','main_slide_speech_notes_removed':True,'original_remote_files_deleted':False,'zip_created':False,'pushed':False}
(DEST/'PUBLICATION_VIEW.json').write_text(json.dumps(view,indent=2)+'\n',encoding='utf-8')
(DEST/'tests/test_publication_policy.py').write_text('''import unittest,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class PublicationPolicyTests(unittest.TestCase):
    def test_documented_notebook_view_is_clear(self):
        view=json.loads((ROOT/'PUBLICATION_VIEW.json').read_text())
        for name,digest in view['view_artifact_sha256'].items():
            path=ROOT/name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),digest)
            for cell in json.loads(path.read_text(encoding='utf-8'))['cells']:
                if cell['cell_type']=='code':
                    self.assertEqual(cell['outputs'],[])
                    self.assertIsNone(cell['execution_count'])
''',encoding='utf-8')
report={'included_overlay_files':len(included),'excluded_files':excluded,'base_remote_files_preserved':True,'candidate':'local/public_candidate','branch':'publish/guardian-authorid-v1','notes':'No push or archive. Candidate based on origin/main; private verification branch must not be pushed.'}
(ROOT/'verification/phase5/publication_preparation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print('Prepared public overlay',len(included),'files; excluded',len(excluded))
