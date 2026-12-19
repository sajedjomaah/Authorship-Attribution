"""Deterministic numerical case summaries and formatting/error associations."""
from collections import Counter
import hashlib
import numpy as np
import pandas as pd
from src.phase3_methods import *


def select_cases(frame,protocol,category,mask,count=2):
    eligible=frame.loc[mask].copy()
    eligible['selection_hash']=eligible.record_id.map(lambda i:hashlib.sha256(f'42|{protocol}|{category}|{i}'.encode()).hexdigest())
    return eligible.sort_values('selection_hash').head(count),len(eligible)


def error_analysis():
    destination=OUT/'3E';destination.mkdir(exist_ok=True)
    flags=pd.read_csv(OUT/'formatting_flags.csv');all_cases=[];selection_counts=[];format_associations=[];pair_counts=[]
    for protocol in PROTOCOL['protocols']:
        frames,labels,_=load_frames(protocol);test=frames['test'];joined=test[['record_id','author','topic'] if 'topic' in test else ['record_id','author']].copy()
        texts=dict(zip(test.record_id,test.text))
        for method in ['tfidf','stylometry','minilm']:
            p=official_predictions(protocol,method);assert p.record_id.tolist()==test.record_id.tolist()
            joined[method]=p.predicted_label.to_numpy();joined[method+'_correct']=joined[method].eq(joined.author)
        for mode in ['frozen','full']:
            p=official_predictions(protocol,mode,neural=True,seed=42);assert p.record_id.tolist()==test.record_id.tolist();joined[mode+'_neural']=p.predicted_label.to_numpy()
        masked=pd.read_csv(OUT/'3A'/protocol/'tfidf/predictions.csv');joined['masked_tfidf']=masked.predicted_label.to_numpy()
        correct=joined[[m+'_correct' for m in ['tfidf','stylometry','minilm']]].sum(1)
        categories=dict(all_three_correct=correct.eq(3),tfidf_error_recovered_by_stylometry=~joined.tfidf_correct&joined.stylometry_correct,
            at_least_two_wrong=correct.le(1),mask_corrected_tfidf=~joined.tfidf_correct&joined.masked_tfidf.eq(joined.author),
            mask_introduced_tfidf=joined.tfidf_correct&joined.masked_tfidf.ne(joined.author),
            frozen_error_full_correct_seed42=joined.frozen_neural.ne(joined.author)&joined.full_neural.eq(joined.author),
            frozen_correct_full_error_seed42=joined.frozen_neural.eq(joined.author)&joined.full_neural.ne(joined.author))
        chosen=[]
        for category,mask in categories.items():
            selected,n=select_cases(joined,protocol,category,mask)
            selection_counts.append(dict(protocol=protocol,category=category,candidate_articles=n,selected_articles=len(selected)))
            if len(selected):chosen.append(selected.assign(category=category))
        for method in ['tfidf','stylometry','minilm']:
            errors=joined.loc[joined[method].ne(joined.author)]
            pairs=errors.groupby(['author',method]).size().rename('count').reset_index().sort_values(['count','author',method],ascending=[False,True,True]).head(2)
            for row in pairs.itertuples(index=False,name=None):
                author,predicted,count=row;category=f'frequent_pair_{method}_{author}_{predicted}'
                selected,n=select_cases(joined,protocol,category,joined.author.eq(author)&joined[method].eq(predicted))
                chosen.append(selected.assign(category=category));selection_counts.append(dict(protocol=protocol,category=category,candidate_articles=n,selected_articles=len(selected)))
            for actual,predicted in [('hugoyoung','martinkettle'),('martinkettle','hugoyoung')]:
                if protocol.startswith('guardian'):pair_counts.append(dict(protocol=protocol,method=method,true_author=actual,predicted_author=predicted,count=int((joined.author.eq(actual)&joined[method].eq(predicted)).sum())))
        if chosen:
            for row in pd.concat(chosen).itertuples():
                text=texts[row.record_id];features=extract_features(text)
                words=Counter(w.casefold() for w in WORD_PATTERN.findall(text) if w.casefold() not in FUNCTION_WORDS)
                all_cases.append(dict(protocol=protocol,category=row.category,record_id=row.record_id,author=row.author,topic=getattr(row,'topic','unannotated'),
                    tfidf=row.tfidf,stylometry=row.stylometry,minilm=row.minilm,masked_tfidf=row.masked_tfidf,frozen_neural=row.frozen_neural,full_neural=row.full_neural,
                    words=len(WORD_PATTERN.findall(text)),chars=len(text),top_content_terms=json.dumps(words.most_common(5)),
                    **{k:features[k] for k in ['sentence_words_mean','word_chars_mean','type_token_ratio','function_the_ratio','function_and_ratio','function_of_ratio','punct_comma_ratio','punct_semicolon_ratio']}))
        dataset='guardian' if protocol.startswith('guardian') else 'reuters'
        cohort=pd.concat(frames.values(),ignore_index=True).merge(flags.loc[flags.dataset.eq(dataset)],on=['record_id','author'],suffixes=('','_audit'),validate='one_to_one')
        cohort.groupby(['author','split'])[['known_html','br','broad_html','email','own_author_label']].sum().to_csv(destination/f'{protocol}_author_split_flags.csv')
        if 'topic' in cohort:cohort.groupby(['topic','split'])[['known_html','br','broad_html']].sum().to_csv(destination/f'{protocol}_topic_split_flags.csv')
        test_flags=joined.merge(flags.loc[flags.dataset.eq(dataset)],on=['record_id','author'],validate='one_to_one')
        for field in ['known_html','br','email','own_author_label']:
            for value,sub in test_flags.groupby(field):
                for method in ['tfidf','stylometry','minilm']:format_associations.append(dict(protocol=protocol,flag=field,value=bool(value),method=method,n=len(sub),accuracy=float(sub[method+'_correct'].mean())))
        # Explicitly requested authors: training-only feature profiles, not selected anecdotes.
        if protocol.startswith('guardian'):
            subset=frames['train'].loc[frames['train'].author.isin(['hugoyoung','martinkettle'])]
            numeric=pd.DataFrame([extract_features(t) for t in subset.text]);numeric['author']=subset.author.to_numpy()
            numeric.groupby('author').mean().to_csv(destination/f'{protocol}_young_kettle_training_features.csv')
    pd.DataFrame(all_cases).to_csv(destination/'selected_cases.csv',index=False);pd.DataFrame(selection_counts).to_csv(destination/'case_selection_counts.csv',index=False)
    pd.DataFrame(format_associations).to_csv(destination/'flag_accuracy_associations.csv',index=False);pd.DataFrame(pair_counts).to_csv(destination/'young_kettle_confusions.csv',index=False)
    print('3E numerical case analysis complete; no article bodies exported.',flush=True)
