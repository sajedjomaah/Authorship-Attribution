"""Approved matched Guardian correction. Originals are read-only references."""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('MKL_NUM_THREADS','4')
from pathlib import Path
import sys,json,hashlib,time,shutil,gc
import numpy as np
import pandas as pd
import joblib
HOME=Path(__file__).resolve().parents[3]
W=Path(os.environ['NLP_CORRECTION_WORKSPACE']).resolve()
REF=Path(os.environ['NLP_REFERENCE_ROOT']).resolve()
if __name__=='__main__' and '--execute-training' not in sys.argv and '--prepare-only' not in sys.argv:
    raise SystemExit('Use scripts/reproduce_corrected.py with explicit isolated workspace and training opt-in.')
sys.path.insert(0,str(W))
from src.minilm_experiments import load_protocol,file_sha256,verified_guardian_embeddings,prepare_documents
from src.classification import classification_metrics,export_evaluation
from src.stylometric_features import extract_features,feature_descriptions
from src.transformer_embeddings import MODEL_REVISION,cached_document_embedding
import src.phase3_methods as pm
OUT=W/'results/guardian_correction'
OUT.mkdir(exist_ok=True)
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x))+'\n',encoding='utf-8')
def original_fit(method,frames,labels,key):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer
    directory={'tfidf':'tfidf_baseline','stylometry':'stylometric','minilm':'transformer_embeddings'}[method]
    status=json.loads((REF/f'results/{directory}/run_status.json').read_text())
    cfg=json.loads((REF/'results/stylometric/run_status.json').read_text())['logistic_regression_config']
    c=status['selected_C'][key]
    model=LogisticRegression(C=c,**cfg)
    vec=None
    if method=='tfidf':
        vcfg=status['tfidf_config'];vcfg['ngram_range']=tuple(vcfg['ngram_range']);vec=TfidfVectorizer(**vcfg)
        mat={s:vec.fit_transform(f.text) if s=='train' else vec.transform(f.text) for s,f in frames.items()}
    elif method=='stylometry':
        names=feature_descriptions().feature.tolist()
        cached=pd.read_csv(REF/'results/stylometric/article_features.csv',float_precision='round_trip').set_index('record_id')
        mat={s:cached.loc[f.record_id,names].reset_index(drop=True) for s,f in frames.items()}
        model=Pipeline([('scaler',StandardScaler()),('classifier',model)])
    else:
        cache=verified_guardian_embeddings(REF,pd.concat(frames.values(),ignore_index=True))
        mat={s:pd.DataFrame(np.stack([cache[i] for i in f.record_id])) for s,f in frames.items()}
        model=Pipeline([('scaler',StandardScaler()),('classifier',model)])
    model.fit(mat['train'],frames['train'].author)
    actual=model.predict(mat['test']);expected=pd.read_csv(REF/f'results/{directory}/test_predictions_{key}.csv')
    assert expected.record_id.tolist()==frames['test'].record_id.tolist()
    np.testing.assert_array_equal(actual,expected.predicted_author)
    target=OUT/'sensitivity'/key/method;target.mkdir(parents=True,exist_ok=False)
    joblib.dump(model,target/'original_model.joblib')
    if vec is not None:joblib.dump(vec,target/'original_vectorizer.joblib')
    return model,vec,mat

def prepare_embeddings():
    import torch
    from transformers import AutoModel,AutoTokenizer
    torch.set_num_threads(4);torch.manual_seed(42);torch.use_deterministic_algorithms(True)
    pool=pd.read_json(W/'data/guardian_prepared/local/primary_document_pool.jsonl',lines=True)
    oldpool=pd.read_json(REF/'data/guardian_prepared/local/primary_document_pool.jsonl',lines=True).set_index('record_id')
    old=verified_guardian_embeddings(REF,pool)
    config=json.loads((W/'results/transformer_embeddings/model_configuration.json').read_text())
    directory=W/'models/transformer_embeddings'/MODEL_REVISION
    tokenizer=AutoTokenizer.from_pretrained(directory,local_files_only=True)
    model=AutoModel.from_pretrained(directory,local_files_only=True,use_safetensors=True);model.requires_grad_(False);model.eval()
    vectors={};diags=[];features=[];deltas=[]
    names=feature_descriptions().feature.tolist()
    original_features=pd.read_csv(REF/'results/stylometric/article_features.csv',float_precision='round_trip').set_index('record_id')
    for row in pool.itertuples():
        changed=row.text!=oldpool.at[row.record_id,'text']
        if changed:
            vector,info=cached_document_embedding(row.record_id,row.text,row.clean_sha256,config,W/'results/transformer_embeddings/cache/corrected_articles',tokenizer,model)
            values=extract_features(row.text)
            for name in names:
                before=float(original_features.at[row.record_id,name]);after=values[name]
                deltas.append(dict(record_id=row.record_id,feature=name,original=before,corrected=after,delta=after-before))
        else:
            vector=old[row.record_id];info={'reused_unchanged':True};values=original_features.loc[row.record_id,names].to_dict()
        vectors[row.record_id]=vector
        diags.append(dict(record_id=row.record_id,changed=changed,cosine_distance=float(1-np.dot(vector,old[row.record_id])),l2_distance=float(np.linalg.norm(vector-old[row.record_id])),**info))
        features.append(dict(record_id=row.record_id,author=row.author,topic=row.topic,**values))
    pd.DataFrame(features).to_csv(W/'results/stylometric/article_features.csv',index=False)
    pd.DataFrame(deltas).to_csv(OUT/'stylometric_changes.csv',index=False)
    pd.DataFrame(diags).to_csv(OUT/'embedding_changes.csv',index=False)
    ids=np.array(list(vectors));matrix=np.stack(list(vectors.values()))
    np.savez_compressed(W/'results/transformer_embeddings/cache/document_embeddings.npz',record_ids=ids,embeddings=matrix,configuration=np.array(json.dumps(config,sort_keys=True)))
    status=json.loads((W/'results/transformer_embeddings/run_status.json').read_text())
    status['input_sha256']['data\\guardian_prepared\\local\\primary_document_pool.jsonl']=file_sha256(W/'data/guardian_prepared/local/primary_document_pool.jsonl')
    status['embedding_matrix_sha256']=hashlib.sha256(matrix.tobytes()).hexdigest()
    status['data_version']='guardian-authorid-v1';save(W/'results/transformer_embeddings/run_status.json',status)
    del model;gc.collect()
    return vectors

def sensitivity(vectors):
    from src.minilm_classifier import load_classifier
    from src.minilm_training import restore_checkpoint
    rows=[];vector_changes=[];verified=[]
    names=feature_descriptions().feature.tolist()
    original_pool=pd.read_json(REF/'data/guardian_prepared/local/primary_document_pool.jsonl',lines=True).set_index('record_id')
    pool=pd.read_json(W/'data/guardian_prepared/local/primary_document_pool.jsonl',lines=True).set_index('record_id')
    ids=pool.index[pool.text.ne(original_pool.text)]
    subset=pool.loc[ids].reset_index();oldsubset=original_pool.loc[ids].reset_index()
    def record(protocol,method,kind,frame,scores,classes):
        for item,score in zip(frame.itertuples(),scores):
            order=np.argsort(-score,kind='stable')
            rows.append(dict(protocol=protocol,method=method,input_version=kind,record_id=item.record_id,author=item.author,split=item.split,predicted_author=classes[order[0]],margin=float(score[order[0]]-score[order[1]]),classes=json.dumps(list(classes)),decision_values=json.dumps(np.asarray(score).tolist()),top_three=json.dumps([classes[i] for i in order[:3]])))
    for key in ['A','B']:
        protocol='guardian_'+key
        frames,labels,_=load_protocol(REF,protocol,('train','validation','test'))
        assign=pd.concat(frames.values(),ignore_index=True).set_index('record_id').split
        new=subset.copy();old=oldsubset.copy();new['split']=new.record_id.map(assign);old['split']=old.record_id.map(assign)
        for method in ['tfidf','stylometry','minilm']:
            fitted,vec,_=original_fit(method,frames,labels,key)
            if method=='tfidf':
                x=vec.transform(old.text);y=vec.transform(new.text)
                for index,rid in enumerate(ids):vector_changes.append(dict(protocol=protocol,record_id=rid,l2_distance=float(np.sqrt((x[index]-y[index]).multiply(x[index]-y[index]).sum())),original_nnz=x[index].nnz,corrected_nnz=y[index].nnz))
            elif method=='stylometry':
                x=pd.DataFrame([extract_features(t) for t in old.text],columns=names);y=pd.DataFrame([extract_features(t) for t in new.text],columns=names)
            else:
                cache=verified_guardian_embeddings(REF,old);x=pd.DataFrame(np.stack([cache[i] for i in old.record_id]));y=pd.DataFrame(np.stack([vectors[i] for i in new.record_id]))
            record(protocol,method,'original',old,fitted.decision_function(x),fitted.classes_)
            record(protocol,method,'corrected',new,fitted.decision_function(y),fitted.classes_)
            verified.append(dict(protocol=protocol,method=method,original_test_predictions_exact=True))
        for mode in ['frozen','partial','full']:
            model=load_classifier(REF,mode,42,4)
            restore_checkpoint(model,REF/f'results/minilm_finetuning/guardian/{key}/{mode}/seed_42/best_checkpoint.pt')
            for kind,frame in [('original',old),('corrected',new)]:
                cache=(verified_guardian_embeddings(REF,frame) if kind=='original' else vectors) if mode=='frozen' else None
                documents=prepare_documents(frame,model.tokenizer,labels,cache)
                import torch
                with torch.inference_mode():scores=np.concatenate([model(d['document']).numpy() for d in documents])
                record(protocol,'neural_'+mode,kind,frame,scores,labels)
            del model;gc.collect()
        print('Fixed-model sensitivity complete',protocol,flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'fixed_model_scores.csv',index=False)
    a=frame.loc[frame.input_version.eq('original')];b=frame.loc[frame.input_version.eq('corrected')]
    merged=a.merge(b,on=['protocol','method','record_id','author','split'],suffixes=('_original','_corrected'),validate='one_to_one')
    merged['prediction_changed']=merged.predicted_author_original.ne(merged.predicted_author_corrected)
    merged.to_csv(OUT/'fixed_model_prediction_changes.csv',index=False)
    pd.DataFrame(vector_changes).to_csv(OUT/'tfidf_vector_changes.csv',index=False)
    save(OUT/'original_reconstruction_verification.json',verified)

def classical():
    runs={}
    for key in ['A','B']:
        protocol='guardian_'+key;frames,labels,_=load_protocol(W,protocol,('train','validation','test'))
        for method in ['tfidf','stylometry','minilm']:
            vec=None
            if method=='tfidf':mat,vec=pm.tfidf_vectors(frames)
            elif method=='stylometry':mat=pm.style_vectors(frames)
            else:mat=pm.original_vectors(protocol,frames)
            run=pm.choose(mat,frames,labels,OUT/'main'/protocol/method,method!='tfidf',accuracy_tie=method!='minilm')
            if vec is not None:joblib.dump(vec,run['directory']/'vectorizer.joblib')
            runs[protocol+'/'+method]=run
    lock=OUT/'main/selection_lock.json';pm.lock_batch(lock,runs)
    comparison=[]
    for name,run in runs.items():
        metrics=pm.evaluate(run,lock);protocol,method=name.split('/');key=protocol[-1]
        directory=W/'results'/dict(tfidf='tfidf_baseline',stylometry='stylometric',minilm='transformer_embeddings')[method]
        export_evaluation(run['frames']['test'],run['model'].predict(run['matrices']['test']),run['labels'],directory,key)
        comparison.append(dict(protocol=protocol,method=method,**metrics))
    pd.DataFrame(comparison).to_csv(OUT/'classical_comparison.csv',index=False)
    print('Corrected classical selections locked and evaluated',flush=True)

if __name__=='__main__':
    started=time.perf_counter()
    if '--prepare-only' in sys.argv:
        prepare_embeddings();raise SystemExit(0)
    if '--classical-only' in sys.argv:
        classical();raise SystemExit(0)
    vectors=prepare_embeddings();sensitivity(vectors);classical()
    save(OUT/'stages_0_2_classical.json',{'status':'completed','seconds':time.perf_counter()-started,'uncertain_activity_box':'retained','data_version':'guardian-authorid-v1'})
