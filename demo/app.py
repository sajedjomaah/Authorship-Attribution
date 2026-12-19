"""Local-only interactive dashboard; uses preserved inference functions, never training."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'demo/local/ui_deps'));sys.path.insert(0,str(ROOT))
import streamlit as st
import numpy as np
import pandas as pd
from demo.run_demo import infer,saved_prediction,MODELS
from src.current_benchmark import corrected_directory
CORRECTED=corrected_directory(ROOT) is not None
from src.stylometric_features import extract_features

st.set_page_config(page_title='Authorship Lab',page_icon='✒',layout='wide',initial_sidebar_state='expanded')
st.markdown('''<style>.block-container{max-width:1180px;padding-top:5rem}h1{letter-spacing:-.04em}div[data-testid="stMetric"]{background:#edf4f6;padding:1rem;border-radius:12px}div[data-testid="stMetricValue"]{font-size:1.5rem;white-space:normal;overflow-wrap:anywhere}footer{visibility:hidden}</style>''',unsafe_allow_html=True)
st.caption('UNIVERSITY NLP PROJECT  /  LOCAL CPU DEMONSTRATION')
if CORRECTED:st.caption('Guardian: corrected preprocessing benchmark. Reuters: unchanged official benchmark.')
st.title('Authorship Lab')
st.markdown('Compare lexical, stylometric and Transformer predictions. **Which signals help identify an author?**')
NAMES={'tfidf':'TF-IDF + Logistic Regression','stylometry':'Stylometry + Logistic Regression','minilm':'Frozen MiniLM + Logistic Regression','neural-frozen':'MiniLM + frozen neural head','neural-partial':'MiniLM — partial fine-tuning','neural-full':'MiniLM — full fine-tuning'}
with st.sidebar:
    st.header('Experiment')
    dataset=st.selectbox('Dataset',['Guardian','Reuters'])
    experiment=st.selectbox('Guardian protocol',['A — mixed topics','B — topic holdout']) if dataset=='Guardian' else None
    protocol='guardian_'+experiment[0] if experiment else 'reuters'
    pool_directory=('guardian_prepared_authorid_v1' if CORRECTED else 'guardian_prepared') if dataset=='Guardian' else 'reuters_prepared'
    local_pool=(ROOT/'data'/pool_directory/'local/primary_document_pool.jsonl').is_file()
    mode=st.radio('Execution',['Live CPU inference','Saved-output fallback'],index=0 if local_pool else 1)
    saved=mode=='Saved-output fallback'
    available=MODELS if saved or dataset=='Reuters' or CORRECTED else [m for m in MODELS if m!='tfidf']
    default='stylometry' if dataset=='Guardian' else 'tfidf'
    method=st.selectbox('Classifier',available,index=available.index(default),format_func=lambda m:NAMES[m])
    compare=st.checkbox('Compare representations',value=False)
    st.caption('Closed-set prediction among 13 authors. Neural configurations use their preserved seed-42 checkpoint; no best-seed selection.')
    if dataset=='Guardian' and not saved and not CORRECTED:st.caption('Guardian TF-IDF is available in saved-output mode; its fitted vectorizer was not exported historically.')
examples=json.loads((ROOT/'demo/examples.json').read_text())[protocol]
left,right=st.columns([2,1])
with left:
    source=st.radio('Article source',['Held-out example'] if saved else ['Held-out example','Synthetic example','Paste an article'],horizontal=True)
    category=st.selectbox('Example',['correct','difficult','recovered'],format_func=lambda x:{'correct':'Correct across the three baseline representations','difficult':'Difficult: at least two baseline errors','recovered':'TF-IDF error recovered by stylometry'}[x]) if source=='Held-out example' else None
    text=None;record_id=examples[category]['record_id'] if category else None
    if record_id:
        st.caption(record_id);st.caption('Selection: '+examples[category]['selection'])
    else:
        value='The committee has reviewed the proposal, but its members remain divided. We should ask whether the evidence supports the claim. A clear answer requires careful comparison, not a confident headline.' if source=='Synthetic example' else ''
        text=st.text_area('Article text (kept in this local session)',value=value,height=200)
        st.caption('Custom and synthetic articles have no known true author. Every classifier still chooses one of its 13 candidates; there is no unknown-author detector.')
with right:
    st.markdown('#### Reading the output')
    st.markdown('**Live:** computes predictions from preserved models.\n\n**Fallback:** reads official saved predictions.\n\nScores are **uncalibrated decision values**, not probabilities or evidence of pure writing style.')
    if saved:st.info('Fallback needs numerical results only. Article bodies, encoders and fitted model binaries are not required. Top-three scores were not saved and will not be invented.')
context=hashlib.sha256(json.dumps([protocol,mode,method,compare,source,category,text],sort_keys=True).encode()).hexdigest()
if st.session_state.get('context')!=context:st.session_state.pop('prediction_payload',None)
st.session_state['context']=context

@st.cache_data(show_spinner=False,max_entries=32)
def live_prediction(article,protocol,method):
    labels,values=infer(article,protocol,method);order=np.argsort(-values,kind='stable')
    return dict(model=method,predicted_author=str(labels[order[0]]),top_candidates=[dict(author=str(labels[i]),score=float(values[i])) for i in order[:3]])

if st.button('Run authorship comparison' if compare else 'Predict author',type='primary'):
    try:
        with st.spinner('Reading saved outputs...' if saved else 'Running preserved classifiers on CPU...'):
            truth=examples[category]['true_author'] if record_id else None
            if record_id and not saved:
                from src.current_benchmark import load_current_protocol as load_protocol
                frames,_,_=load_protocol(ROOT,protocol,('test',));row=frames['test'].loc[frames['test'].record_id.eq(record_id)]
                if len(row)!=1:raise ValueError('Held-out identity mismatch.')
                text=row.iloc[0].text;truth=row.iloc[0].author
            if not saved and (text is None or not text.strip()):raise ValueError('Enter a nonempty article or choose an example.')
            methods=list(dict.fromkeys(([method]+(['tfidf','stylometry','minilm'] if dataset=='Reuters' or saved else ['stylometry','minilm'])))) if compare else [method]
            predictions=[]
            for chosen in methods:
                result=saved_prediction(protocol,chosen,record_id) if saved else live_prediction(text,protocol,chosen)
                if not saved and record_id:
                    expected=saved_prediction(protocol,chosen,record_id)
                    if result['predicted_author']!=expected['predicted_author']:raise ValueError('Live prediction does not match the preserved official output; use fallback and inspect the environment.')
                result.update(true_author=truth,correct=result['predicted_author']==truth if truth is not None else None)
                predictions.append(result)
            measurements=None if saved else {k:extract_features(text)[k] for k in ['sentence_words_mean','word_chars_mean','type_token_ratio','function_the_ratio','punct_comma_ratio']}
            st.session_state['prediction_payload']=dict(protocol=protocol,execution=mode,record_id=record_id,results=predictions,measurements=measurements)
    except Exception as error:
        st.error(str(error));st.info('Switch to Saved-output fallback for a corpus-free demonstration. See the demonstration guide for environment and artifact checks.')
payload=st.session_state.get('prediction_payload')
if payload:
    st.divider();first=payload['results'][0];a,b,c=st.columns(3)
    a.metric('Predicted author',first['predicted_author']);b.metric('True author',first['true_author'] or 'Unknown / custom input');c.metric('Outcome','Correct' if first['correct'] else 'Incorrect' if first['correct'] is False else 'Not evaluated')
    st.caption(payload['execution']+' · '+payload['protocol'])
    tabs=st.tabs(['Candidate scores','Model comparison','Writing measurements'])
    with tabs[0]:
        for result in payload['results']:
            st.markdown('##### '+NAMES[result['model']])
            if result['top_candidates']:
                table=pd.DataFrame(result['top_candidates']).rename(columns={'author':'Candidate author','score':'Uncalibrated score'})
                st.dataframe(table,hide_index=True,use_container_width=True)
                st.bar_chart(table.set_index('Candidate author'),color='#187E87')
            else:st.caption('Only the official top-1 prediction is available. No candidate scores are fabricated.')
        st.caption('Higher decision values rank candidates within one model. Values are not calibrated probabilities and cannot be compared numerically across models.')
    with tabs[1]:st.dataframe(pd.DataFrame([dict(Model=NAMES[r['model']],Prediction=r['predicted_author'],Truth=r['true_author'] or 'Unknown',Correct=r['correct']) for r in payload['results']]),hide_index=True,use_container_width=True)
    with tabs[2]:
        if payload['measurements']:
            descriptions={'sentence_words_mean':'Mean sentence length (words)','word_chars_mean':'Mean word length (characters)','type_token_ratio':'Distinct lowercased word types / word tokens','function_the_ratio':'the tokens / word tokens','punct_comma_ratio':'Comma characters / all characters'}
            st.dataframe(pd.DataFrame([{'Measurement':descriptions[k],'Value':v} for k,v in payload['measurements'].items()]),hide_index=True,use_container_width=True)
            st.caption('Descriptive features are predictive associations, not causal explanations of this prediction.')
        else:st.caption('Fallback does not load article bodies. See the preserved numerical feature tables for article-level measurements.')
    st.download_button('Download prediction summary (no article text)',json.dumps(payload,indent=2),file_name='authorship_demo_prediction.json',mime='application/json')
else:
    st.divider();st.markdown('#### Ready to explore')
    st.markdown('Start with **Guardian → Stylometry → Correct**, then select **Difficult**. Switch to **Reuters → TF-IDF** and compare representations. Use **Frozen MiniLM** to demonstrate the Transformer path.')
with st.expander('Scientific context and limitations'):
    st.markdown('Official best accuracies: Guardian A stylometry 74.31%; Guardian B stylometry 68.81%; Reuters TF-IDF 80.35%. This dashboard performs inference only. It does not train, tune or change official results. Accuracy alone does not establish pure writing-style recognition. Existing dataset-usage caveats remain documented; no article text is included in exported summaries.')
