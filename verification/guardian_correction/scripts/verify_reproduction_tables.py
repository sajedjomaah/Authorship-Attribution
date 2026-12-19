"""Verify historical Guardian reproduction and Reuters inference without refitting."""
from pathlib import Path
import sys,json
import pandas as pd
import numpy as np
import joblib
ROOT=Path(__file__).resolve().parents[3];H=ROOT/'verification/phase5/local/historical';REF=ROOT/'verification/phase5/local/reference';sys.path.insert(0,str(REF))
from src.minilm_experiments import load_protocol,file_sha256
from src.reuters_neural import verified_reuters_embeddings
from src.stylometric_features import feature_descriptions,extract_features
checks=[]
for folder in ['tfidf_baseline','stylometric','transformer_embeddings','mpnet_embeddings']:
    old=json.loads((REF/f'results/{folder}/run_status.json').read_text());new=json.loads((H/f'results/{folder}/run_status.json').read_text());assert old['selected_C']==new['selected_C']
    for key in ['A','B']:
        for stem in ['test_predictions','confusion_matrix','classification_report']:
            a=pd.read_csv(REF/f'results/{folder}/{stem}_{key}.csv');b=pd.read_csv(H/f'results/{folder}/{stem}_{key}.csv')
            pd.testing.assert_frame_equal(a,b,check_dtype=False,atol=1e-12,rtol=1e-10)
        checks.append({'folder':folder,'experiment':key,'selected_C':new['selected_C'][key],'predictions_confusions_reports_match':True})
for relative in ['data/guardian_prepared/local/primary_document_pool.jsonl','data/guardian_prepared/manifests/experiment_A.csv','data/guardian_prepared/manifests/experiment_B.csv']:
    assert file_sha256(REF/relative)==file_sha256(H/relative)
a=pd.read_csv(REF/'results/stylometric/article_features.csv',float_precision='round_trip');b=pd.read_csv(H/'results/stylometric/article_features.csv',float_precision='round_trip');pd.testing.assert_frame_equal(a,b,check_dtype=False,atol=1e-12,rtol=1e-10)
frames,labels,_=load_protocol(REF,'reuters',('train','validation','test'));assert [len(frames[s]) for s in frames]==[503,130,636]
assert sum(len(f) for f in frames.values())==1269
frame=frames['test'];directory=REF/'results/reuters_baselines';cache=verified_reuters_embeddings(REF,frame)
reuters=[]
for method in ['tfidf','stylometry','minilm']:
    model=joblib.load(directory/method/'classifier.joblib')
    if method=='tfidf':matrix=joblib.load(directory/method/'vectorizer.joblib').transform(frame.text)
    elif method=='stylometry':matrix=pd.read_csv(directory/'stylometry/features_test.csv',float_precision='round_trip')[feature_descriptions().feature.tolist()]
    else:matrix=pd.DataFrame(np.stack([cache[i] for i in frame.record_id]))
    expected=pd.read_csv(directory/method/'test_predictions_reuters.csv');assert expected.record_id.tolist()==frame.record_id.tolist();np.testing.assert_array_equal(model.predict(matrix),expected.predicted_author)
    reuters.append({'method':method,'held_out_CPU_inference_predictions':636,'matches_saved':True,'training_repeated':False})
(ROOT/'verification/phase5/table_reproduction_verification.json').write_text(json.dumps({'status':'passed','Guardian':checks,'Guardian_prepared_pool_and_manifest_hashes_exact':True,'Guardian_93_features_match':True,'Reuters':reuters,'Reuters_scope':'Existing fitted LR models, existing verified cached embeddings, full held-out predictions. No Reuters fitting, source preparation regeneration or neural training repeated.'},indent=2)+'\n',encoding='utf-8')
print('Historical Guardian tables and full Reuters classical CPU inference verified')
