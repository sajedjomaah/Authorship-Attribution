"""Read-only CPU demonstration of preserved authorship classifiers; never fits models."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.stylometric_features import extract_features
from src.current_benchmark import current_predictions,corrected_directory
def official_predictions(protocol,method,neural=False,seed=42):
    return current_predictions(ROOT,protocol,method,neural,seed)

MODELS=['tfidf','stylometry','minilm','neural-frozen','neural-partial','neural-full']


def guardian_style_logits(text,experiment):
    """Reconstruct inference exactly from saved standardized LR parameters, without fitting."""
    directory=ROOT/'results/stylometric'
    scaler=pd.read_csv(directory/f'scaler_{experiment}.csv',float_precision='round_trip').set_index('feature')
    table=pd.read_csv(directory/'coefficients.csv',float_precision='round_trip')
    coef=table.loc[table.Experiment.eq(experiment)].pivot(index='Author',columns='Feature',values='Coefficient').loc[:,scaler.index]
    bias=pd.read_csv(directory/'intercepts.csv',float_precision='round_trip')
    bias=bias.loc[bias.Experiment.eq(experiment)].set_index('Author').loc[coef.index].Intercept.to_numpy()
    features=extract_features(text)
    x=(np.array([features[k] for k in scaler.index])-scaler.training_mean.to_numpy())/scaler.training_scale.to_numpy()
    return coef.index.to_numpy(),x@coef.to_numpy().T+bias


def frozen_vector(text):
    """Reuse the project's complete-document encoder; no historical cache is written."""
    import torch
    from transformers import AutoModel,AutoTokenizer
    from src.transformer_embeddings import encode_document,MODEL_REVISION
    torch.set_num_threads(4)
    directory=ROOT/'models/transformer_embeddings'/MODEL_REVISION
    tokenizer=AutoTokenizer.from_pretrained(directory,local_files_only=True,trust_remote_code=False)
    model=AutoModel.from_pretrained(directory,local_files_only=True,use_safetensors=True,trust_remote_code=False)
    model.requires_grad_(False);model.eval()
    vector,diagnostics=encode_document(text,tokenizer,model,254,256)
    return vector


def infer(text,protocol,method):
    """Return the original class-order decision values, not calibrated probabilities."""
    import joblib
    guardian=protocol.startswith('guardian');experiment=protocol[-1]
    corrected=corrected_directory(ROOT) if guardian else None
    if corrected is not None and not method.startswith('neural-'):
        directory=corrected/f'main/{protocol}/{method}'
        model=joblib.load(directory/'model.joblib')
        if method=='tfidf':matrix=joblib.load(directory/'vectorizer.joblib').transform([text])
        elif method=='stylometry':matrix=pd.DataFrame([extract_features(text)])
        else:matrix=np.array([frozen_vector(text)])
        return model.classes_,model.decision_function(matrix)[0]
    if method=='stylometry' and guardian:return guardian_style_logits(text,experiment)
    if method.startswith('neural-'):
        import torch
        from src.minilm_classifier import load_classifier,tokenize_document
        from src.minilm_training import restore_checkpoint
        dataset,name=('guardian',experiment) if guardian else ('reuters','official')
        mode=method.split('-',1)[1];directory=(corrected/f'neural/guardian/{name}/{mode}/seed_42') if corrected is not None else ROOT/f'results/minilm_finetuning/{dataset}/{name}/{mode}/seed_42'
        config=json.loads((directory/'configuration.json').read_text())
        model=load_classifier(ROOT,mode,42);restore_checkpoint(model,directory/'best_checkpoint.pt')
        with torch.inference_mode():logits=model(tokenize_document(text,model.tokenizer)).numpy()[0]
        return np.array(config['labels']),logits
    if method=='tfidf' and guardian:
        raise ValueError('Historical Guardian TF-IDF fitted objects were not exported. Use --saved with a held-out example, or choose stylometry/MiniLM for live inference.')
    if method=='minilm':
        vector=frozen_vector(text)
        if guardian:
            with np.load(ROOT/f'results/transformer_embeddings/classifier_parameters_{experiment}.npz',allow_pickle=False) as saved:
                x=(vector-saved['scaler_mean'])/saved['scaler_scale']
                return saved['classes'],x@saved['coefficients'].T+saved['intercept']
        matrix=np.array([vector])
    elif method=='stylometry':matrix=pd.DataFrame([extract_features(text)])
    else:
        vectorizer=joblib.load(ROOT/'results/reuters_baselines/tfidf/vectorizer.joblib');matrix=vectorizer.transform([text])
    classifier=joblib.load(ROOT/f'results/reuters_baselines/{method}/classifier.joblib')
    return classifier.classes_,classifier.decision_function(matrix)[0]


def saved_prediction(protocol,method,record_id):
    neural=method.startswith('neural-');name=method.split('-',1)[1] if neural else method
    prediction=official_predictions(protocol,name,neural=neural,seed=42)
    row=prediction.loc[prediction.record_id.eq(record_id)]
    if len(row)!=1:raise ValueError('Record is not an official test example.')
    row=row.iloc[0]
    return dict(model=method,execution='saved official top-1 output; no live inference',predicted_author=row.predicted_label,
                true_author=row.true_label,correct=bool(row.true_label==row.predicted_label),top_candidates=None,
                score_description='No candidate scores are stored in the official prediction CSV; none are invented.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',choices=['guardian','reuters'],default='guardian')
    parser.add_argument('--experiment',choices=['A','B'],default='A')
    parser.add_argument('--model',choices=MODELS,default='stylometry')
    parser.add_argument('--example',choices=['correct','difficult','recovered'],default='correct')
    parser.add_argument('--record-id');parser.add_argument('--text-file',type=Path);parser.add_argument('--text')
    parser.add_argument('--saved',action='store_true');parser.add_argument('--compare',action='store_true')
    parser.add_argument('--list-examples',action='store_true')
    args=parser.parse_args();protocol=f'guardian_{args.experiment}' if args.dataset=='guardian' else 'reuters'
    examples=json.loads((ROOT/'demo/examples.json').read_text())[protocol]
    if args.list_examples:print(json.dumps(examples,indent=2));return
    synthetic=args.text_file is not None or args.text is not None
    if args.saved and synthetic:parser.error('--saved requires an official held-out example, not custom text.')
    record_id=args.record_id or examples[args.example]['record_id'];truth=None
    if synthetic:text=args.text_file.read_text(encoding='utf-8') if args.text_file else args.text;record_id=None
    elif not args.saved:
        from src.current_benchmark import load_current_protocol as load_protocol
        frames,_,_=load_protocol(ROOT,protocol,('test',));row=frames['test'].loc[frames['test'].record_id.eq(record_id)]
        if len(row)!=1:parser.error('Record ID must belong to this protocol test set.')
        text=row.iloc[0].text;truth=row.iloc[0].author
    if not args.saved and (not isinstance(text,str) or not text.strip()):parser.error('Text must be nonempty.')
    methods=MODELS if args.saved and args.compare else (['stylometry','minilm'] if args.compare and args.dataset=='guardian' else ['tfidf','stylometry','minilm']) if args.compare else [args.model]
    result=dict(protocol=protocol,record_id=record_id,closed_set_authors=13,neural_seed=42,results=[])
    for method in methods:
        if args.saved:prediction=saved_prediction(protocol,method,record_id)
        else:
            labels,values=infer(text,protocol,method);order=np.argsort(-values,kind='stable');predicted=str(labels[order[0]])
            prediction=dict(model=method,execution='live CPU inference from preserved fitted parameters',predicted_author=predicted,true_author=truth,
                correct=bool(predicted==truth) if truth is not None else None,
                top_candidates=[dict(author=str(labels[i]),score=float(values[i])) for i in order[:3]],
                score_description='Uncalibrated decision values / neural logits; not comparable across models and not probabilities.')
            if truth is not None:assert predicted==saved_prediction(protocol,method,record_id)['predicted_author'],'Live prediction differs from official output.'
        result['results'].append(prediction)
    if not args.saved:
        features=extract_features(text);result['measurements']={k:features[k] for k in ['sentence_words_mean','word_chars_mean','type_token_ratio','function_the_ratio','punct_comma_ratio']}
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
