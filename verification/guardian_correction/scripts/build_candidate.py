"""Build a reviewable corrected-data candidate;never fit or evaluate any model."""
from pathlib import Path
import json,hashlib,re,sys,shutil
import pandas as pd
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[3])
parser.add_argument('--output',type=Path,required=True,help='Fresh separate corrected-data directory; never overwritten.')
args=parser.parse_args()
ROOT=args.root.resolve();sys.path.insert(0,str(ROOT))
from src.guardian_preparation import normalize
from src.guardian_audit import shingle_pairs
from src.experiment_data import load_prepared_files,attach_texts
OUT=args.output.resolve();AUDIT=ROOT/'verification/guardian_correction'
if OUT.exists():raise FileExistsError('Preserve the existing candidate;do not silently rebuild over it.')
for name in ['local','manifests','diagnostics']:(OUT/name).mkdir(parents=True,exist_ok=True)
(OUT/'.gitignore').write_text('/local/\n',encoding='utf-8')
source=ROOT/'data/guardian_prepared/local/primary_document_pool.jsonl';source_bytes=source.read_bytes()
rows=[json.loads(line) for line in source.read_text(encoding='utf-8').splitlines()]
rules=[dict(record_id='Guardian/Guardian_original/UK/peterpreston/007.txt',rule_id='terminal_full_author_signature',pattern=r'<BR>\s*Peter Preston\s*\Z'),dict(record_id='Guardian/Guardian_original/World/nickcohen/004.txt',rule_id='named_more_from_footer',pattern=r'More from\s*<B>Nick Cohen</B>[^\n]*\Z')]
rules += [dict(record_id=f'Guardian/Guardian_original/World/georgemonbiot/{i:03d}.txt',rule_id='terminal_author_website',pattern=r'www\.monbiot\.com\s*\Z') for i in [1,2,4,5,6,10]]
lookup={r['record_id']:r for r in rows};ledger=[]
for rule in rules:
 row=lookup[rule['record_id']];text=row['text'];m=re.search(rule['pattern'],text);assert m and m.end()==len(text),rule['record_id']
 # Exact reviewed-record allowlist plus anchored suffix;no blanket name deletion,
 # HTML stripping,whitespace trimming or replacement placeholder is applied.
 changed=text[:m.start()]+text[m.end():];assert changed.strip()
 removed=text[m.start():m.end()]
 ledger.append(dict(record_id=row['record_id'],author=row['author'],topic=row['topic'],rule_id=rule['rule_id'],original_clean_sha256=row['clean_sha256'],corrected_clean_sha256=hashlib.sha256(changed.encode()).hexdigest(),removed_start=m.start(),removed_end=m.end(),removed_chars=len(removed),removed_whitespace_tokens=len(removed.split()),removed_sha256=hashlib.sha256(removed.encode()).hexdigest(),original_chars=len(text),corrected_chars=len(changed),original_words=row['words'],corrected_words=len(changed.split())))
 row['text']=changed;row['clean_sha256']=hashlib.sha256(changed.encode()).hexdigest();row['normalized_sha256']=hashlib.sha256(normalize(changed).encode()).hexdigest();row['words']=len(changed.split());row['chars']=len(changed)
assert len(rows)==284 and len(ledger)==8 and len({r['author'] for r in rows})==13
# Preserve every original field and row order,updating only text and its derived
# hash/length fields. raw_sha256 and original duplicate-group IDs are provenance.
pool_path=OUT/'local/primary_document_pool.jsonl'
pool_path.write_text(''.join(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n' for row in rows),encoding='utf-8')
pd.DataFrame(ledger).to_csv(OUT/'diagnostics/correction_ledger.csv',index=False)
original_by_id={r['record_id']:r for r in [json.loads(x) for x in source.read_text(encoding='utf-8').splitlines()]}
changed_ids={r['record_id'] for r in ledger};assert {r['record_id'] for r in rows if r['text']!=original_by_id[r['record_id']]['text']}==changed_ids
for row in rows:
 old=original_by_id[row['record_id']]
 assert all(row[k]==old[k] for k in old if k not in ['text','clean_sha256','normalized_sha256','words','chars'])
 if row['record_id'] not in changed_ids:assert row==old
assignment_hashes={};affected=[];manifest_source_hashes={}
for experiment in ['A','B']:
 old_path=ROOT/f'data/guardian_prepared/manifests/experiment_{experiment}.csv';old=pd.read_csv(old_path,float_precision='round_trip');new=old.copy()
 for field in ['clean_sha256','normalized_sha256','words','chars']:new[field]=new.record_id.map({r['record_id']:r[field] for r in rows})
 assignment_columns=['record_id','author','topic','duplicate_group','raw_sha256','split','experiment']
 pd.testing.assert_frame_equal(old[assignment_columns],new[assignment_columns],check_exact=True)
 assert new.split.value_counts().to_dict()==dict(test=109,train=97,validation=78)
 assignment_hashes[experiment]=hashlib.sha256(new[assignment_columns].to_json(orient='records').encode()).hexdigest()
 manifest_source_hashes[experiment]=hashlib.sha256(old_path.read_bytes()).hexdigest()
 new.to_csv(OUT/f'manifests/experiment_{experiment}.csv',index=False)
 affected+=new.loc[new.record_id.isin(changed_ids),['record_id','author','topic','split','experiment']].to_dict('records')
pd.DataFrame(affected).to_csv(OUT/'diagnostics/affected_assignments.csv',index=False)
# Reuse the exact original duplicate-detection implementation/thresholds.
frame=pd.DataFrame(rows);assert frame.clean_sha256.is_unique and frame.normalized_sha256.is_unique
pairs=shingle_pairs(frame,.8);pairs.to_csv(OUT/'diagnostics/near_duplicate_candidates.csv',index=False)
assert len(pairs)==0,'Correction introduced a reuse candidate:stop and review without changing splits.'
pool,manifests=load_prepared_files(pool_path,{e:OUT/f'manifests/experiment_{e}.csv' for e in ['A','B']})
for e,m in manifests.items():
 joined=attach_texts(m,pool,e);assert len(joined)==284 and joined.author.nunique()==13
metadata=dict(version='guardian-authorid-v1-candidate',status='candidate_data_only_not_approved_for_model_training',original_pool_sha256=hashlib.sha256(source_bytes).hexdigest(),corrected_pool_sha256=hashlib.sha256(pool_path.read_bytes()).hexdigest(),records=284,authors=13,changed_articles=8,unchanged_articles=276,
 original_manifest_sha256=manifest_source_hashes,assignment_hashes=assignment_hashes,split_sizes=dict(train=97,validation=78,test=109),same_ids_labels_topics_assignments=True,only_text_hash_length_fields_updated=True,
 no_global_whitespace_or_punctuation_cleanup=True,exact_or_normalized_duplicates=0,near_duplicate_candidates=0,near_duplicate_thresholds=dict(jaccard=.8,containment=.9,minimum_shared_shingles=50),
 unresolved_case=dict(record_id='Guardian/Guardian_original/World/catherinebennett/001.txt',kind='First-name-labelled activity box;editorial-content versus metadata status uncertain',action='Unchanged pending explicit decision before corrected-data fitting'),
 correction_rules=rules,model_training_performed=False,inference_sensitivity_performed=False,official_artifacts_overwritten=False,
 artifact_sha256={str(p.relative_to(OUT)).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.rglob('*') if p.is_file()})
(OUT/'summary.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
assert hashlib.sha256(source.read_bytes()).hexdigest()==metadata['original_pool_sha256']
print('CANDIDATE_CREATED',json.dumps({k:metadata[k] for k in ['version','records','authors','changed_articles','unchanged_articles','corrected_pool_sha256','model_training_performed']}))
