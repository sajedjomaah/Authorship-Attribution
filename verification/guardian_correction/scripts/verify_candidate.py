"""Data-only integrity and original-artifact preservation checks; no fitting."""
from pathlib import Path
import hashlib
import json
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
original = ROOT / 'data/guardian_prepared'
candidate = ROOT / 'data/guardian_prepared_authorid_v1'
summary = json.loads((candidate / 'summary.json').read_text(encoding='utf-8'))
a = pd.read_json(original / 'local/primary_document_pool.jsonl', lines=True).set_index('record_id')
b = pd.read_json(candidate / 'local/primary_document_pool.jsonl', lines=True).set_index('record_id')
assert list(a.index) == list(b.index) and len(a) == 284
assert a.author.nunique() == b.author.nunique() == 13
changed = a.text.ne(b.text)
assert int(changed.sum()) == 8
pd.testing.assert_frame_equal(a.loc[~changed], b.loc[~changed])
mutable = {'text','clean_sha256','normalized_sha256','words','chars'}
pd.testing.assert_frame_equal(a.drop(columns=list(mutable)), b.drop(columns=list(mutable)))
for rule in summary['correction_rules']:
    rid = rule['record_id']
    match = re.search(rule['pattern'], a.at[rid,'text'])
    assert match and b.at[rid,'text'] == a.at[rid,'text'][:match.start()]
assert a.at[summary['unresolved_case']['record_id'],'text'] == b.at[summary['unresolved_case']['record_id'],'text']
for experiment in ['A','B']:
    x = pd.read_csv(original / f'manifests/experiment_{experiment}.csv')
    y = pd.read_csv(candidate / f'manifests/experiment_{experiment}.csv')
    stable = [c for c in x if c not in mutable]
    pd.testing.assert_frame_equal(x[stable], y[stable])
    assert y.groupby('split').size().to_dict() == {'train':97,'validation':78,'test':109}
    assert y.groupby('split').author.nunique().eq(13).all()
assert sha(candidate / 'local/primary_document_pool.jsonl') == summary['corrected_pool_sha256']
review = pd.read_csv(ROOT / 'verification/guardian_correction/all_article_review_ledger.csv')
assert len(review) == 284 and review.boundary_review_completed.all() and review.candidate_review_completed.all()
start = json.loads((ROOT / '.git/phase5_start.json').read_text(encoding='utf-8-sig'))
checks = {}
for group in ['tracked_sha256','protected_local_artifacts']:
    base = ROOT/'verification/phase5/local/reference' if group == 'tracked_sha256' else ROOT
    errors = [name for name, expected in start[group].items() if not (base/name).is_file() or sha(base/name) != expected]
    assert not errors, (group, errors)
    checks[group] = len(start[group])
report = {'status':'passed','checks':checks,'records':284,'changed':8,'unchanged':276,'all_original_hashes_unchanged':True,'scope':'Data-only checker; complete pipeline status is recorded separately','model_inference_executed':False,'model_training_executed':False}
(ROOT / 'verification/guardian_correction/verification_results.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report))
