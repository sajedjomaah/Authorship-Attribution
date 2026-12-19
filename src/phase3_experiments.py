"""Predefined masked/formatting LR experiments and nested Reuters size curves."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from src.phase3_methods import *


def variant_embeddings(dataset,variant,texts):
    import torch
    from transformers import AutoModel,AutoTokenizer
    from src.transformer_embeddings import MODEL_REVISION,cached_document_embedding
    protocol='guardian_A' if dataset=='guardian' else 'reuters'
    frames,_,_=load_frames(protocol);pool=pd.concat(frames.values(),ignore_index=True)
    original=original_vectors(protocol,frames)
    old={i:v for s,f in frames.items() for i,v in zip(f.record_id,original[s].to_numpy())}
    directory=ROOT/'models/transformer_embeddings'/MODEL_REVISION
    source=json.loads((ROOT/'results/transformer_embeddings/run_status.json').read_text())
    assert all(file_sha256(directory/name)==digest for name,digest in source['model_artifact_sha256'].items())
    torch.set_num_threads(4);torch.manual_seed(42);torch.use_deterministic_algorithms(True)
    tokenizer=AutoTokenizer.from_pretrained(directory,local_files_only=True)
    encoder=AutoModel.from_pretrained(directory,local_files_only=True,use_safetensors=True);encoder.requires_grad_(False);encoder.eval()
    config=json.loads((ROOT/'results/transformer_embeddings/model_configuration.json').read_text())
    config.update(preprocessing_version=f'phase3-{variant}',scientific_protocol_sha256=check_protocol(),extractor_sha256=file_sha256(ROOT/'src/transformer_embeddings.py'))
    vectors={};diagnostics=[];started=time.perf_counter()
    for index,row in enumerate(pool.itertuples()):
        text=texts[row.record_id];digest=hashlib.sha256(text.encode()).hexdigest()
        if text==row.text:
            vectors[row.record_id]=old[row.record_id];info=dict(reused_original=True)
        else:
            vectors[row.record_id],info=cached_document_embedding(row.record_id,text,digest,config,OUT/'cache'/variant/dataset,tokenizer,encoder,batch_size=16)
            info['reused_original']=False
        diagnostics.append(dict(record_id=row.record_id,original_sha256=row.clean_sha256,transformed_sha256=digest,**info))
        if (index+1)%100==0:print('Frozen variant embeddings',dataset,variant,index+1,'/',len(pool),flush=True)
    assert all(not p.requires_grad for p in encoder.parameters())
    assert all(file_sha256(directory/name)==digest for name,digest in source['model_artifact_sha256'].items())
    destination=OUT/'cache'/variant/dataset;destination.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(destination/'aggregate.npz',record_ids=np.array(list(vectors)),embeddings=np.stack(list(vectors.values())),configuration=np.array(json.dumps(config,sort_keys=True)))
    (OUT/variant).mkdir(exist_ok=True)
    pd.DataFrame(diagnostics).to_csv(OUT/variant/f'embedding_diagnostics_{dataset}.csv',index=False)
    save_json(OUT/variant/f'embedding_configuration_{dataset}.json',dict(**config,model_artifact_sha256=source['model_artifact_sha256'],seconds=time.perf_counter()-started))
    return vectors


def changed_frames(original,texts):
    result={s:f.copy() for s,f in original.items()}
    for frame in result.values():frame['text']=frame.record_id.map(texts)
    return result


def matrix_by_id(vectors,frames):
    return {s:pd.DataFrame(np.stack([vectors[i] for i in f.record_id])) for s,f in frames.items()}


def variant_experiments(variant,text_maps,protocols,structural_control=False):
    destination=OUT/variant;destination.mkdir(exist_ok=True)
    datasets=sorted(set('guardian' if p.startswith('guardian') else 'reuters' for p in protocols))
    embedded={d:variant_embeddings(d,variant,text_maps[d]) for d in datasets}
    runs={};metadata=[];style_deltas=[];control_checks=[]
    groups=pd.read_csv(ROOT/'results/scientific_analysis/feature_groups.csv')
    retained=groups.loc[groups.Group.isin(PROTOCOL['masking']['preserved_stylometry_groups']),'feature'].tolist()
    for protocol in protocols:
        originals,labels,_=load_frames(protocol);dataset='guardian' if protocol.startswith('guardian') else 'reuters'
        frames=changed_frames(originals,text_maps[dataset])
        styles=style_vectors(frames)
        original_style=style_vectors(originals)
        for split in frames:
            for feature in styles[split]:
                style_deltas.append(dict(protocol=protocol,split=split,feature=feature,original_mean=float(original_style[split][feature].mean()),transformed_mean=float(styles[split][feature].mean())))
        for method in ['tfidf','stylometry','minilm']:
            began=time.perf_counter();vectorizer=None
            if method=='tfidf':matrices,vectorizer=tfidf_vectors(frames)
            elif method=='stylometry':matrices=styles
            else:matrices=matrix_by_id(embedded[dataset],frames)
            name=f'{protocol}/{method}'
            run=choose(matrices,frames,labels,destination/protocol/method,method!='tfidf',accuracy_tie=(method!='minilm'))
            if vectorizer is not None:joblib.dump(vectorizer,run['directory']/'vectorizer.joblib')
            runs[name]=run;metadata.append(dict(protocol=protocol,method=method,fit_seconds=time.perf_counter()-began,features=matrices['train'].shape[1]))
        if structural_control:
            corrected={s:styles[s][retained].copy() for s in frames}
            punctuation=groups.loc[groups.Group.eq('Punctuation'),'feature']
            for split in frames:
                ratio=frames[split].text.str.len().to_numpy()/originals[split].text.str.len().to_numpy()
                corrected[split].loc[:,punctuation]=corrected[split][punctuation].mul(ratio,axis=0)
                np.testing.assert_allclose(corrected[split],original_style[split][retained],atol=1e-12,rtol=1e-12)
            name=f'{protocol}/structural83'
            runs[name]=choose({s:original_style[s][retained] for s in frames},originals,labels,destination/protocol/'structural83',True)
            runs[name]['masked_control_test']=corrected['test']
            control_checks.append(dict(protocol=protocol,features=len(retained),original_masked_features_identical=True))
    lock=destination/'selection_lock.json';lock_batch(lock,runs)
    rows=[];changes=[]
    for name,run in runs.items():
        protocol,method=name.split('/');metrics=evaluate(run,lock)
        if method=='structural83':
            np.testing.assert_array_equal(run['model'].predict(run['matrices']['test']),run['model'].predict(run['masked_control_test']))
            rows.append(dict(protocol=protocol,method=method,variant='original_and_masked_invariant_control',**metrics));continue
        original=official_predictions(protocol,method);transformed=pd.read_csv(run['directory']/'predictions.csv')
        assert original.record_id.tolist()==transformed.record_id.tolist()
        labels=run['labels'];old=score_predictions(original,labels)
        rows.append(dict(protocol=protocol,method=method,variant='original_reused',**old))
        rows.append(dict(protocol=protocol,method=method,variant=variant,**metrics))
        for a,b in zip(original.itertuples(),transformed.itertuples()):
            changes.append(dict(protocol=protocol,method=method,record_id=a.record_id,true_label=a.true_label,
                original_prediction=a.predicted_label,transformed_prediction=b.predicted_label,
                corrected=(a.predicted_label!=a.true_label and b.predicted_label==a.true_label),introduced=(a.predicted_label==a.true_label and b.predicted_label!=a.true_label),prediction_changed=a.predicted_label!=b.predicted_label))
    pd.DataFrame(rows).to_csv(destination/'comparison.csv',index=False);pd.DataFrame(changes).to_csv(destination/'prediction_changes.csv',index=False)
    pd.DataFrame(metadata).to_csv(destination/'fit_runtime.csv',index=False);pd.DataFrame(style_deltas).to_csv(destination/'stylometric_feature_changes.csv',index=False)
    if control_checks:pd.DataFrame(control_checks).to_csv(destination/'structural_control_verification.csv',index=False)
    print(variant,'experiments complete',len(runs),flush=True)


def size_curves():
    destination=OUT/'3B';destination.mkdir(exist_ok=True)
    base,labels,_=load_frames('reuters');styles=style_vectors(base);embeddings=original_vectors('reuters',base)
    indexed={method:dict(zip(base['train'].record_id,matrix['train'].to_numpy())) for method,matrix in [('stylometry',styles),('minilm',embeddings)]}
    runs={};records=[];counts=[]
    for seed in PROTOCOL['size_curves']['subset_seeds']:
        subsets=nested_subsets(base['train'],seed)
        previous=set()
        for fraction,subset in subsets.items():
            assert previous<=set(subset.record_id);previous=set(subset.record_id)
            if fraction==1:continue
            assert subset.author.nunique()==13
            for author,count in subset.author.value_counts().items():counts.append(dict(seed=seed,fraction=fraction,author=author,articles=int(count)))
            frames={**base,'train':subset.reset_index(drop=True)}
            for method in ['tfidf','stylometry','minilm']:
                began=time.perf_counter();vectorizer=None
                if method=='tfidf':matrices,vectorizer=tfidf_vectors(frames)
                else:
                    source=styles if method=='stylometry' else embeddings
                    matrices={**source,'train':pd.DataFrame(np.stack([indexed[method][i] for i in frames['train'].record_id]),columns=source['train'].columns)}
                name=f'{method}/fraction_{fraction}/seed_{seed}'
                run=choose(matrices,frames,labels,destination/name,method!='tfidf',accuracy_tie=method!='minilm')
                if vectorizer is not None:joblib.dump(vectorizer,run['directory']/'vectorizer.joblib')
                runs[name]=run;records.append(dict(run=name,method=method,fraction=fraction,subset_seed=seed,train_articles=len(subset),fit_seconds=time.perf_counter()-began,reused=False))
    lock=destination/'selection_lock.json';lock_batch(lock,runs)
    for record in records:record.update(evaluate(runs[record['run']],lock))
    for method in ['tfidf','stylometry','minilm']:
        prediction=official_predictions('reuters',method);scores=score_predictions(prediction,labels)
        choice=json.loads((ROOT/'results/reuters_baselines'/method/'selection.json').read_text())
        records.append(dict(run=f'{method}/official_full_reused',method=method,fraction=1.,subset_seed=None,train_articles=503,fit_seconds=0,reused=True,selected_C=choice['selected_C'],validation_macro_f1=choice['validation_macro_f1'],**scores))
    # Add selected validation metrics for every genuinely fitted subset.
    for record in records:
        if not record['reused']:record['validation_macro_f1']=runs[record['run']]['selection']['validation_macro_f1']
    pd.DataFrame(records).to_csv(destination/'learning_curve_runs.csv',index=False);pd.DataFrame(counts).to_csv(destination/'per_author_subset_counts.csv',index=False)
    table=pd.DataFrame(records);statistics=table.groupby(['method','fraction','train_articles'])[['accuracy','macro_f1']].agg(['mean','std','min','max','count'])
    statistics.to_csv(destination/'learning_curve_statistics.csv')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for method in ['tfidf','stylometry','minilm']:
        g=table.loc[table.method.eq(method)].groupby('train_articles')
        for ax,metric in zip(axes,['accuracy','macro_f1']):
            mean=g[metric].mean();std=g[metric].std();ax.errorbar(mean.index,mean,yerr=std.fillna(0),marker='o',label=method,capsize=3)
    for ax,title in zip(axes,['Test accuracy','Test macro-F1']):ax.set_title(title);ax.set_xlabel('Training articles');ax.set_ylim(0,1);ax.legend()
    fig.tight_layout();fig.savefig(destination/'learning_curves.png',dpi=180);plt.close(fig)
    print('3B complete: 27 subset fits, full results reused once per representation.',flush=True)
