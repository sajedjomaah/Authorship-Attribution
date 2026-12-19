"""Training-only feature analysis, controlled ablations and topic diagnostics."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from src.phase3_methods import *


def variance_statistics(values,authors):
    values=np.asarray(values,dtype=float);authors=np.asarray(authors);mean=values.mean(0)
    between=np.zeros(values.shape[1]);within=np.zeros(values.shape[1])
    for author in sorted(set(authors)):
        subset=values[authors==author];center=subset.mean(0)
        between+=len(subset)*(center-mean)**2;within+=((subset-center)**2).sum(0)
    total=between+within
    return between/len(values),within/len(values),np.divide(between,total,out=np.zeros_like(total),where=total>1e-15)


def feature_analysis():
    destination=OUT/'3C';destination.mkdir(exist_ok=True);groups=pd.read_csv(ROOT/'results/scientific_analysis/feature_groups.csv')
    names=feature_descriptions().feature.tolist();assert groups.feature.tolist()==names
    evidence=[];ablation=[]
    for protocol in PROTOCOL['protocols']:
        frames,labels,_=load_frames(protocol);features=style_vectors(frames);training=features['train'].to_numpy();authors=frames['train'].author
        scale=StandardScaler().fit(training);assert scale.n_samples_seen_==len(training)
        for adjusted in [False,True]:
            values=training
            if adjusted:
                length=np.log1p(frames['train'].words.to_numpy())[:,None]
                regression=LinearRegression().fit(length,training);values=training-regression.predict(length)
                values=StandardScaler().fit_transform(values)
            else:values=scale.transform(training)
            between,within,eta=variance_statistics(values,authors)
            for index,feature in enumerate(names):evidence.append(dict(protocol=protocol,length_adjusted=adjusted,feature=feature,group=groups.iloc[index].Group,
                between_variance=between[index],within_variance=within[index],eta_squared=eta[index],between_within_ratio=between[index]/(within[index]+1e-12)))
        if protocol=='reuters':
            full=json.loads((ROOT/'results/reuters_baselines/stylometry/selection.json').read_text())
            ablation.append(dict(protocol=protocol,removed_group='None (official full reused)',retained_features=93,selected_C=full['selected_C'],validation_macro_f1=full['validation_macro_f1'],delta_macro_f1=0))
            for group in groups.Group.unique():
                retained=groups.loc[groups.Group.ne(group),'feature'].tolist()
                matrices={s:features[s][retained] for s in ['train','validation']}
                run=choose(matrices,{s:frames[s] for s in ['train','validation']},labels,destination/'ablation'/group.replace('/','_'),True)
                score=run['selection']['validation_macro_f1']
                ablation.append(dict(protocol=protocol,removed_group=group,retained_features=len(retained),selected_C=run['selection']['selected_C'],validation_macro_f1=score,delta_macro_f1=score-full['validation_macro_f1']))
    table=pd.DataFrame(evidence);table.to_csv(destination/'feature_variance.csv',index=False)
    aggregate=table.groupby(['protocol','length_adjusted','group'])[['eta_squared','between_variance','within_variance','between_within_ratio']].mean().reset_index()
    aggregate.to_csv(destination/'group_variance.csv',index=False)
    pd.DataFrame(ablation).to_csv(destination/'reuters_ablation_validation.csv',index=False)
    historical=pd.read_csv(ROOT/'results/scientific_analysis/ablation_validation_summary.csv');historical.to_csv(destination/'guardian_ablation_reused.csv',index=False)
    # Existing standardized fitted coefficients are descriptive predictive associations.
    import joblib
    model=joblib.load(ROOT/'results/reuters_baselines/stylometry/classifier.joblib').named_steps['classifier']
    coefficients=pd.DataFrame(abs(model.coef_).mean(0),index=names,columns=['mean_absolute_coefficient']).reset_index(names='feature').merge(groups[['feature','Group']],on='feature')
    coefficients.to_csv(destination/'reuters_coefficient_associations.csv',index=False)
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(14,4))
    for axis,adjusted in zip(axes,[False,True]):
        matrix=aggregate.loc[aggregate.length_adjusted.eq(adjusted)].pivot(index='group',columns='protocol',values='eta_squared')
        matrix.plot.bar(ax=axis,rot=35);axis.set_title('Training eta-squared'+(' after log-length residualization' if adjusted else ''));axis.set_ylim(0,1)
    fig.tight_layout();fig.savefig(destination/'stylometric_separation.png',dpi=180);plt.close(fig)
    # Feature distributions use training measurements only, with existing definitions.
    fig,axes=plt.subplots(2,3,figsize=(15,8));selected=['sentence_words_mean','word_chars_mean','type_token_ratio','function_the_ratio','punct_comma_ratio','punctuation_char_ratio']
    for axis,feature in zip(axes.ravel(),selected):
        values=[];labels_plot=[]
        for protocol in PROTOCOL['protocols']:
            frames,_,_=load_frames(protocol);x=np.array([extract_features(t)[feature] for t in frames['train'].text]);values.append(x);labels_plot.append(protocol)
        axis.boxplot(values,tick_labels=labels_plot,showfliers=False);axis.set_title(feature)
    fig.tight_layout();fig.savefig(destination/'training_feature_distributions.png',dpi=180);plt.close(fig)
    print('3C complete: six validation-only Reuters ablations; Guardian results reused.',flush=True)


def topic_probes():
    destination=OUT/'3D';destination.mkdir(exist_ok=True)
    frames,_,_=load_frames('guardian_A');labels=sorted(frames['train'].topic.unique());assert labels==['Politics','UK','World']
    assert all(sorted(f.topic.unique())==labels for f in frames.values())
    audit=pd.concat(frames.values(),ignore_index=True)
    pd.crosstab(audit.author,audit.topic).to_csv(destination/'author_topic_counts.csv')
    pd.crosstab(audit.split,audit.topic).to_csv(destination/'split_topic_counts.csv')
    from scipy.stats import chi2_contingency
    contingency=pd.crosstab(frames['train'].author,frames['train'].topic);chi2=chi2_contingency(contingency)[0]
    save_json(destination/'association.json',dict(training_cramers_v=float(np.sqrt(chi2/(len(frames['train'])*min(contingency.shape[0]-1,contingency.shape[1]-1)))),author_topics_are_not_independent_design_guarantee=False))
    tfidf,vectorizer=tfidf_vectors(frames);styles=style_vectors(frames);vectors=original_vectors('guardian_A',frames)
    runs={}
    for method,matrices in [('tfidf',tfidf),('stylometry',styles),('minilm',vectors)]:
        # Common topic selection includes accuracy tie-breaking for every representation.
        runs[method]=choose(matrices,frames,labels,destination/method,method!='tfidf',accuracy_tie=True,target='topic')
        if method=='tfidf':
            svd=TruncatedSVD(n_components=32,random_state=42);dense={'train':svd.fit_transform(matrices['train'])}
            dense.update({s:svd.transform(matrices[s]) for s in ['validation','test']})
        else:dense={s:np.asarray(matrices[s]) for s in matrices}
        authors=frames['train'].author.to_numpy();centers={a:dense['train'][authors==a].mean(0) for a in set(authors)}
        centered={s:pd.DataFrame(dense[s]-np.stack([centers[a] for a in f.author])) for s,f in frames.items()}
        runs[method+'_author_centered']=choose(centered,frames,labels,destination/(method+'_author_centered'),True,accuracy_tie=True,target='topic')
    lock=destination/'selection_lock.json';lock_batch(lock,runs)
    results=[]
    for name,run in runs.items():results.append(dict(method=name,**evaluate(run,lock)))
    # Topic dummy has no hyperparameters and uses training topic labels only.
    dummy=DummyClassifier(strategy='most_frequent',random_state=42).fit(np.zeros((97,1)),frames['train'].topic)
    predicted=dummy.predict(np.zeros((109,1)));truth=frames['test'].topic
    score=classification_metrics(truth,predicted,labels)
    results.append(dict(method='majority',weighted_f1=f1_score(truth,predicted,average='weighted',zero_division=0),**score))
    pd.DataFrame(dict(record_id=frames['test'].record_id,true_label=truth,predicted_label=predicted)).to_csv(destination/'dummy_predictions.csv',index=False)
    pd.DataFrame(classification_report(truth,predicted,labels=labels,output_dict=True,zero_division=0)).T.to_csv(destination/'dummy_report.csv')
    pd.DataFrame(confusion_matrix(truth,predicted,labels=labels),index=labels,columns=labels).to_csv(destination/'dummy_confusion_matrix.csv')
    pd.DataFrame(results).to_csv(destination/'topic_results.csv',index=False)
    print('3D complete: main probes and train-only author-centered sensitivities.',flush=True)
