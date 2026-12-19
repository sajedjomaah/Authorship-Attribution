"""Author-stratified, document-paired percentile bootstrap with fixed labels."""
import numpy as np
import pandas as pd
from src.phase3_methods import *


def stratified_weights(truth,labels,n_resamples,seed):
    truth=np.asarray(truth);rng=np.random.default_rng(seed);weights=np.zeros((n_resamples,len(truth)),dtype=np.int16)
    for label in labels:
        ids=np.flatnonzero(truth==label)
        if not len(ids):raise ValueError('Every fixed author must be represented.')
        weights[:,ids]=rng.multinomial(len(ids),np.repeat(1/len(ids),len(ids)),size=n_resamples)
    assert np.all(weights.sum(1)==len(truth))
    return weights


def resampled_metrics(truth,prediction,labels,weights):
    truth=np.asarray(truth);prediction=np.asarray(prediction);n=len(labels);confusion=np.zeros((len(weights),n,n),dtype=np.int32)
    for i,label in enumerate(labels):
        for j,predicted in enumerate(labels):
            ids=np.flatnonzero((truth==label)&(prediction==predicted))
            if len(ids):confusion[:,i,j]=weights[:,ids].sum(1)
    diagonal=np.diagonal(confusion,axis1=1,axis2=2).astype(float)
    denominator=confusion.sum(1)+confusion.sum(2)
    f1=np.divide(2*diagonal,denominator,out=np.zeros_like(diagonal),where=denominator>0).mean(1)
    return dict(accuracy=diagonal.sum(1)/len(truth),macro_f1=f1)


def bootstrap_analysis():
    destination=OUT/'3F';destination.mkdir(exist_ok=True);intervals=[];differences=[]
    for index,protocol in enumerate(PROTOCOL['protocols']):
        frames,labels,_=load_frames(protocol);test=frames['test'];truth=test.author.to_numpy()
        weights=stratified_weights(truth,labels,10000,2027+index);predictions={};observed={};boot={}
        for method in ['tfidf','stylometry','minilm']:
            original=official_predictions(protocol,method);assert original.record_id.tolist()==test.record_id.tolist()
            predictions[method]=[original.predicted_label.to_numpy()]
            transformed=pd.read_csv(OUT/'3A'/protocol/method/'predictions.csv');assert transformed.record_id.tolist()==test.record_id.tolist()
            predictions['masked_'+method]=[transformed.predicted_label.to_numpy()]
            if protocol.startswith('guardian'):
                formatted=pd.read_csv(OUT/'3E_format'/protocol/method/'predictions.csv');predictions['format_'+method]=[formatted.predicted_label.to_numpy()]
        seeds=[42,43,44] if protocol=='reuters' else [42]
        for mode in ['frozen','partial','full']:
            group=[]
            for seed in seeds:
                p=official_predictions(protocol,mode,neural=True,seed=seed);assert p.record_id.tolist()==test.record_id.tolist()
                group.append(p.predicted_label.to_numpy())
                if protocol=='reuters':predictions[f'{mode}_seed_{seed}']=[p.predicted_label.to_numpy()]
            predictions[mode+'_head' if mode=='frozen' else mode]=group
        if protocol=='reuters':
            p=pd.read_csv(ROOT/'results/reuters_baselines/dummy/test_predictions_reuters.csv');predictions['majority']=[p.predicted_author.to_numpy()]
        for name,prediction_list in predictions.items():
            per_seed=[resampled_metrics(truth,p,labels,weights) for p in prediction_list]
            boot[name]={metric:np.mean([b[metric] for b in per_seed],axis=0) for metric in ['accuracy','macro_f1']}
            values=[classification_metrics(truth,p,labels) for p in prediction_list]
            observed[name]={metric:float(np.mean([v[metric] for v in values])) for metric in ['accuracy','macro_f1']}
            for metric in ['accuracy','macro_f1']:
                lo,hi=np.quantile(boot[name][metric],[.025,.975])
                intervals.append(dict(protocol=protocol,method=name,metric=metric,estimate=observed[name][metric],ci_low=lo,ci_high=hi,resamples=10000,training_models=len(prediction_list),conditional_on_observed_trained_models=True))
        pairs=[('stylometry','tfidf'),('minilm','tfidf'),('frozen_head','minilm'),('partial','frozen_head'),('full','frozen_head'),('full','partial'),('full','tfidf')]
        pairs += [('masked_'+m,m) for m in ['tfidf','stylometry','minilm']]
        if protocol.startswith('guardian'):pairs += [('format_'+m,m) for m in ['tfidf','stylometry','minilm']]
        for first,second in pairs:
            for metric in ['accuracy','macro_f1']:
                values=boot[first][metric]-boot[second][metric];lo,hi=np.quantile(values,[.025,.975])
                differences.append(dict(protocol=protocol,first=first,second=second,metric=metric,estimate=observed[first][metric]-observed[second][metric],ci_low=lo,ci_high=hi,resamples=10000,paired_same_document_ids=True))
        print('Bootstrap complete',protocol,'models',len(predictions),'resamples 10000',flush=True)
    pd.DataFrame(intervals).to_csv(destination/'confidence_intervals.csv',index=False);pd.DataFrame(differences).to_csv(destination/'paired_differences.csv',index=False)
    save_json(destination/'configuration.json',dict(resamples=10000,seed=2027,seed_offset_by_protocol=True,labels='Fixed original 13-author sets',author_stratified=True,paired_same_ids=True,neural_seed_mean='Joint IDs across three observed trained models; not pooled predictions',multiplicity_adjusted=False))
    import matplotlib.pyplot as plt
    df=pd.DataFrame(differences);selected=df.loc[df.metric.eq('macro_f1')&df['first'].isin(['masked_tfidf','masked_stylometry','masked_minilm','full'])]
    fig,ax=plt.subplots(figsize=(11,8));y=np.arange(len(selected));ax.hlines(y,selected.ci_low,selected.ci_high);ax.scatter(selected.estimate,y);ax.axvline(0,color='black',linestyle='--')
    ax.set_yticks(y,[f'{r.protocol}: {r.first} - {r.second}' for r in selected.itertuples()]);ax.set_xlabel('Paired macro-F1 difference, exploratory 95% percentile interval');fig.tight_layout();fig.savefig(destination/'paired_intervals.png',dpi=180);plt.close(fig)
