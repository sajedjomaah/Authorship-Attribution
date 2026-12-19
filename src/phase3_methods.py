"""Small shared functions for the frozen Phase 3 scientific protocol."""
import hashlib
import json
from pathlib import Path
import re
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix,f1_score

from src.classification import classification_metrics,rank_candidates,select_scaled_logistic_regression
from src.minilm_experiments import load_protocol,file_sha256
from src.stylometric_features import extract_features,feature_descriptions,FUNCTION_WORDS,WORD_PATTERN

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/scientific_analysis_phase3'
PROTOCOL=json.loads((ROOT/'configs/scientific_analysis_phase3.json').read_text())
LABELS={}


def save_json(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def check_protocol():
    freeze=json.loads((OUT/'protocol_freeze.json').read_text())
    assert file_sha256(ROOT/freeze['protocol_file'])==freeze['protocol_sha256']
    return freeze['protocol_sha256']


def load_frames(protocol):
    frames,labels,provenance=load_protocol(ROOT,protocol,('train','validation','test'))
    LABELS[protocol]=labels
    return frames,labels,provenance


def original_vectors(protocol,frames):
    from src.minilm_experiments import verified_guardian_embeddings
    from src.reuters_neural import verified_reuters_embeddings
    all_rows=pd.concat(frames.values(),ignore_index=True)
    cache=(verified_guardian_embeddings if protocol.startswith('guardian') else verified_reuters_embeddings)(ROOT,all_rows)
    return {s:pd.DataFrame(np.stack([cache[i] for i in f.record_id])) for s,f in frames.items()}


def style_vectors(frames):
    names=feature_descriptions().feature.tolist()
    originals=all(f.text.map(lambda t:hashlib.sha256(t.encode()).hexdigest()).eq(f.clean_sha256).all() for f in frames.values())
    if originals:
        first=next(iter(frames.values())).iloc[0].record_id
        if str(first).startswith('Guardian/'):
            cached=pd.read_csv(ROOT/'results/stylometric/article_features.csv',float_precision='round_trip')
        else:
            cached=pd.concat([pd.read_csv(ROOT/f'results/reuters_baselines/stylometry/features_{split}.csv',float_precision='round_trip') for split in ['train','validation','test']],ignore_index=True)
        assert cached.record_id.is_unique
        cached=cached.set_index('record_id')
        result={split:cached.loc[frame.record_id,names].reset_index(drop=True) for split,frame in frames.items()}
    else:
        result={s:pd.DataFrame([extract_features(text) for text in f.text],columns=names) for s,f in frames.items()}
    assert all(np.isfinite(x.to_numpy()).all() for x in result.values())
    return result


def tfidf_vectors(frames):
    config=json.loads((ROOT/'results/tfidf_baseline/run_status.json').read_text())['tfidf_config']
    config['ngram_range']=tuple(config['ngram_range'])
    vectorizer=TfidfVectorizer(**config)
    matrices={'train':vectorizer.fit_transform(frames['train'].text)}
    matrices.update({s:vectorizer.transform(f.text) for s,f in frames.items() if s!='train'})
    df=np.asarray((matrices['train']>0).sum(0)).ravel()
    np.testing.assert_allclose(vectorizer.idf_,np.log((1+len(frames['train']))/(1+df))+1)
    return matrices,vectorizer


def choose(matrices,frames,labels,directory,scaled,accuracy_tie=True,target='author'):
    """Only train and validation labels are consumed here; test scoring is separate."""
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    config=PROTOCOL['classifier']
    if scaled:
        data={s:(pd.DataFrame(matrices[s]),frames[s][target]) for s in ['train','validation']}
        result=select_scaled_logistic_regression(data,PROTOCOL['C_values'],config,labels,accuracy_tiebreak=accuracy_tie)
        model,c,scores=result['pipeline'],result['selected_C'],result['validation']
    else:
        candidates=[];fitted={}
        for c in PROTOCOL['C_values']:
            model=LogisticRegression(C=c,**config)
            with warnings.catch_warnings():
                warnings.simplefilter('error',ConvergenceWarning);model.fit(matrices['train'],frames['train'][target])
            predicted=model.predict(matrices['validation'])
            candidates.append(dict(C=c,**classification_metrics(frames['validation'][target],predicted,labels)));fitted[c]=model
        scores=rank_candidates(candidates,accuracy_tiebreak=accuracy_tie);c=float(scores.iloc[0].C);model=fitted[c]
    joblib.dump(model,directory/'model.joblib')
    scores.to_csv(directory/'validation.csv',index=False)
    selected=dict(selected_C=float(c),validation_macro_f1=float(scores.iloc[0].macro_f1),validation_accuracy=float(scores.iloc[0].accuracy),
        model_sha256=file_sha256(directory/'model.joblib'),training_ids_sha256=hashlib.sha256('\n'.join(frames['train'].record_id).encode()).hexdigest(),
        train_count=len(frames['train']),features=int(matrices['train'].shape[1]),classifier_config=PROTOCOL['classifier'],C_candidates=PROTOCOL['C_values'],labels=labels,target=target,scaled=scaled,accuracy_tiebreak=accuracy_tie,protocol_sha256=check_protocol(),test_used=False)
    save_json(directory/'selection.json',selected)
    pd.DataFrame({'record_id':frames['train'].record_id}).to_csv(directory/'training_ids.csv',index=False)
    return dict(model=model,selection=selected,directory=directory,matrices=matrices,frames=frames,labels=labels,target=target)


def lock_batch(path,runs):
    path=Path(path)
    if path.exists():raise FileExistsError('Selection batch already locked.')
    save_json(path,{name:run['selection'] for name,run in runs.items()})


def evaluate(run,lock_path):
    directory=run['directory'];selection=run['selection']
    lock=json.loads(Path(lock_path).read_text())
    assert any(value==selection for value in lock.values())
    assert file_sha256(directory/'model.joblib')==selection['model_sha256']
    if (directory/'metrics.json').exists():raise FileExistsError('Preserve completed evaluation.')
    frame=run['frames']['test'];truth=frame[run['target']];prediction=run['model'].predict(run['matrices']['test'])
    metrics={**classification_metrics(truth,prediction,run['labels']), 'weighted_f1':f1_score(truth,prediction,average='weighted',zero_division=0),
        'correct':int(np.sum(np.asarray(truth)==prediction)),'n':len(frame),'selected_C':selection['selected_C']}
    columns=[c for c in ['record_id','author','topic'] if c in frame]
    saved=frame[columns].copy();saved['true_label']=truth.to_numpy();saved['predicted_label']=prediction;saved.to_csv(directory/'predictions.csv',index=False)
    pd.DataFrame(classification_report(truth,prediction,labels=run['labels'],output_dict=True,zero_division=0)).T.to_csv(directory/'classification_report.csv')
    pd.DataFrame(confusion_matrix(truth,prediction,labels=run['labels']),index=run['labels'],columns=run['labels']).to_csv(directory/'confusion_matrix.csv')
    save_json(directory/'metrics.json',metrics)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig,ax=plt.subplots(figsize=(10,8));ConfusionMatrixDisplay.from_predictions(truth,prediction,labels=run['labels'],ax=ax,xticks_rotation=90,colorbar=False)
    fig.tight_layout();fig.savefig(directory/'confusion_matrix.png',dpi=160);plt.close(fig)
    return metrics


def official_predictions(protocol,method,neural=False,seed=42):
    if neural:
        dataset,name=('guardian',protocol[-1]) if protocol.startswith('guardian') else ('reuters','official')
        directory=ROOT/f'results/minilm_finetuning/{dataset}/{name}/{method}/seed_{seed}/test_evaluation'
        suffix=protocol
    else:
        if protocol=='reuters':directory=ROOT/'results/reuters_baselines'/dict(tfidf='tfidf',stylometry='stylometry',minilm='minilm')[method];suffix='reuters'
        else:directory=ROOT/'results'/dict(tfidf='tfidf_baseline',stylometry='stylometric',minilm='transformer_embeddings')[method];suffix=protocol[-1]
    result=pd.read_csv(directory/f'test_predictions_{suffix}.csv').rename(columns={'author':'true_label','predicted_author':'predicted_label'})
    return result[['record_id','true_label','predicted_label']]


def score_predictions(prediction,labels):
    return {**classification_metrics(prediction.true_label,prediction.predicted_label,labels),
        'weighted_f1':f1_score(prediction.true_label,prediction.predicted_label,average='weighted',zero_division=0)}


def nested_subsets(frame,seed):
    rng=np.random.default_rng(seed);order={a:g.sort_values('record_id').iloc[rng.permutation(len(g))] for a,g in frame.groupby('author',sort=True)}
    return {fraction:pd.concat([g.iloc[:max(1,int(np.floor(len(g)*fraction))) ] for g in order.values()],ignore_index=True) for fraction in PROTOCOL['size_curves']['fractions']}
