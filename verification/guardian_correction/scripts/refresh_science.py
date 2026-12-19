"""Refresh only affected Guardian science; copy Reuters evidence without fitting."""
from pathlib import Path
import sys,json,time,hashlib,shutil,os
import numpy as np
import pandas as pd
HOME=Path(__file__).resolve().parents[3]
W=Path(os.environ['NLP_CORRECTION_WORKSPACE']).resolve()
REF=Path(os.environ['NLP_REFERENCE_ROOT']).resolve()
if __name__=='__main__' and '--execute-training' not in sys.argv:
    raise SystemExit('Use scripts/reproduce_corrected.py with explicit isolated workspace and training opt-in.')
sys.path.insert(0,str(W))
from src.phase3_methods import *
from src.phase3_transformations import ContentMasker,strip_formatting,BROAD_HTML,KNOWN_HTML
from src.phase3_experiments import variant_experiments
from src.phase3_diagnostics import variance_statistics,topic_probes
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
HIST=REF/'results/scientific_analysis_phase3'

def variants():
    masked=json.loads((REF/'results/scientific_analysis_phase3/local/masked_texts.json').read_text(encoding='utf-8'))
    formatted=json.loads((REF/'results/scientific_analysis_phase3/local/format_clean_texts.json').read_text(encoding='utf-8'))
    ledger=pd.read_csv(HIST/'masking_ledger.csv').set_index('record_id');flags=pd.read_csv(HIST/'formatting_flags.csv').set_index('record_id')
    oldpool=pd.read_json(REF/'data/guardian_prepared/local/primary_document_pool.jsonl',lines=True).set_index('record_id')
    frames,_,_=load_frames('guardian_A');pool=pd.concat(frames.values(),ignore_index=True);masker=ContentMasker()
    for row in pool.itertuples():
        if row.text!=oldpool.at[row.record_id,'text']:
            value,info=masker.transform(row.text);assert masker.transform(row.text)[0]==value
            masked['guardian'][row.record_id]=value;formatted['guardian'][row.record_id]=strip_formatting(row.text)
            for k,v in dict(original_sha256=row.clean_sha256,masked_sha256=hashlib.sha256(value.encode()).hexdigest(),**info).items():ledger.at[row.record_id,k]=v
            import re
            for k,v in dict(broad_html=bool(BROAD_HTML.search(row.text)),known_html=bool(KNOWN_HTML.search(row.text)),br=bool(re.search(r'<\s*/?\s*br\b[^>]*>',row.text,re.I)),entity=bool(re.search(r'&(?:[A-Za-z][A-Za-z0-9]+|#\d+|#x[0-9a-fA-F]+);',row.text)),email=bool(re.search(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}',row.text)),own_author_label=bool(re.search(re.escape(row.author),re.sub(r'[^A-Za-z]','',row.text),re.I)),guardian_marker=bool(re.search(r'guardian\.(?:co\.uk|com)',row.text,re.I))).items():flags.at[row.record_id,k]=v
    save_json(OUT/'local/masked_texts.json',masked);save_json(OUT/'local/format_clean_texts.json',formatted)
    ledger.reset_index().to_csv(OUT/'masking_ledger.csv',index=False);flags.reset_index().to_csv(OUT/'formatting_flags.csv',index=False)
    for fields,name in [(['dataset'],'dataset'),(['dataset','author'],'author'),(['dataset','topic'],'topic')]:
        grouped=ledger.groupby(fields)[['tokens','masked_tokens']].sum();grouped['mask_rate']=grouped.masked_tokens/grouped.tokens;grouped.to_csv(OUT/f'masking_rates_{name}.csv')
    return masked,formatted

def feature_analysis():
    groups=pd.read_csv(W/'results/scientific_analysis/feature_groups.csv');names=feature_descriptions().feature.tolist()
    evidence=[];ablations=[]
    for protocol in ['guardian_A','guardian_B']:
        frames,labels,_=load_frames(protocol);features=style_vectors(frames);training=features['train'].to_numpy();authors=frames['train'].author
        for adjusted in [False,True]:
            if adjusted:
                length=np.log1p(frames['train'].words.to_numpy())[:,None];regression=LinearRegression().fit(length,training);values=StandardScaler().fit_transform(training-regression.predict(length))
            else:values=StandardScaler().fit_transform(training)
            between,within,eta=variance_statistics(values,authors)
            for index,feature in enumerate(names):evidence.append(dict(protocol=protocol,length_adjusted=adjusted,feature=feature,group=groups.iloc[index].Group,between_variance=between[index],within_variance=within[index],eta_squared=eta[index],between_within_ratio=between[index]/(within[index]+1e-12)))
        full=json.loads((W/f'results/guardian_correction/main/{protocol}/stylometry/selection.json').read_text())
        for group in groups.Group.unique():
            retained=groups.loc[groups.Group.ne(group),'feature'].tolist();mat={s:features[s][retained] for s in ['train','validation']}
            run=choose(mat,{s:frames[s] for s in ['train','validation']},labels,OUT/'3C/guardian_ablation'/protocol/group.replace('/','_'),True)
            sel=run['selection'];ablations.append(dict(Experiment=protocol[-1],Removed_group=group,Removed_features=93-len(retained),Retained_features=len(retained),Selected_C=sel['selected_C'],Validation_accuracy=sel['validation_accuracy'],Validation_macro_f1=sel['validation_macro_f1'],Full_validation_macro_f1=full['validation_macro_f1'],Delta_macro_f1=sel['validation_macro_f1']-full['validation_macro_f1']))
    destination=OUT/'3C';destination.mkdir(exist_ok=True)
    table=pd.DataFrame(evidence);old=pd.read_csv(HIST/'3C/feature_variance.csv');table=pd.concat([table,old.loc[old.protocol.eq('reuters')]],ignore_index=True)
    table.to_csv(destination/'feature_variance.csv',index=False)
    aggregate=table.groupby(['protocol','length_adjusted','group'])[['eta_squared','between_variance','within_variance','between_within_ratio']].mean().reset_index();aggregate.to_csv(destination/'group_variance.csv',index=False)
    ablation=pd.DataFrame(ablations);ablation.to_csv(destination/'guardian_ablation_reused.csv',index=False);ablation.to_csv(destination/'guardian_ablation_corrected.csv',index=False)
    ablation.to_csv(W/'results/scientific_analysis/ablation_validation_summary.csv',index=False)
    for name in ['reuters_ablation_validation.csv','reuters_coefficient_associations.csv','ablation_deltas.png']:
        if (HIST/'3C'/name).exists():shutil.copy2(HIST/'3C'/name,destination/name)
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(14,4))
    for axis,adjusted in zip(axes,[False,True]):aggregate.loc[aggregate.length_adjusted.eq(adjusted)].pivot(index='group',columns='protocol',values='eta_squared').plot.bar(ax=axis,rot=35);axis.set_ylim(0,1);axis.set_title('Training eta-squared'+(' after length residualization' if adjusted else ''))
    fig.tight_layout();fig.savefig(destination/'stylometric_separation.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(15,8))
    for axis,feature in zip(axes.ravel(),['sentence_words_mean','word_chars_mean','type_token_ratio','function_the_ratio','punct_comma_ratio','punctuation_char_ratio']):
        values=[]
        for protocol in ['guardian_A','guardian_B','reuters']:
            frames,_,_=load_frames(protocol);values.append(style_vectors(frames)['train'][feature])
        axis.boxplot(values,tick_labels=['guardian_A','guardian_B','reuters'],showfliers=False);axis.set_title(feature)
    fig.tight_layout();fig.savefig(destination/'training_feature_distributions.png',dpi=180);plt.close(fig)

def combine_reuters(relative):
    path=OUT/relative;old=HIST/relative
    if not old.exists():return
    if not path.exists():path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(old,path);return
    a=pd.read_csv(path);b=pd.read_csv(old)
    if 'protocol' in b and 'protocol' in a:
        pd.concat([a.loc[a.protocol.ne('reuters')],b.loc[b.protocol.eq('reuters')]],ignore_index=True).to_csv(path,index=False)

def pre():
    masked,formatted=variants()
    variant_experiments('3A',masked,['guardian_A','guardian_B'],structural_control=True)
    for name in ['comparison.csv','prediction_changes.csv','fit_runtime.csv','stylometric_feature_changes.csv','structural_control_verification.csv']:combine_reuters('3A/'+name)
    shutil.copytree(HIST/'3A/reuters',OUT/'3A/reuters',dirs_exist_ok=True)
    shutil.copytree(HIST/'3B',OUT/'3B',dirs_exist_ok=True)
    feature_analysis();topic_probes();variant_experiments('3E_format',formatted,['guardian_A','guardian_B'])
    save_json(OUT/'guardian_pre_neural_status.json',dict(status='completed',Reuters_experiments_repeated=0,Guardian_ablation_selections=12))

def post():
    import src.phase3_methods as methods
    methods.PROTOCOL['protocols']=['guardian_A','guardian_B']
    from src.phase3_errors import error_analysis
    from src.phase3_bootstrap import bootstrap_analysis
    error_analysis();bootstrap_analysis()
    for name in ['3E/selected_cases.csv','3E/case_selection_counts.csv','3E/flag_accuracy_associations.csv','3E/young_kettle_confusions.csv','3F/confidence_intervals.csv','3F/paired_differences.csv']:combine_reuters(name)
    save_json(OUT/'guardian_refresh_status.json',dict(status='completed',Reuters_experiments_repeated=0,uncertain_activity_box_retained=True))

if __name__=='__main__':
    (pre if len(sys.argv)==1 or sys.argv[1]=='pre' else post)()
