"""Consolidate completed corrected runs without replacing historical artifacts."""
from pathlib import Path
import sys,json,subprocess,shutil,hashlib,datetime,os
import numpy as np
import pandas as pd
import joblib
HOME=Path(__file__).resolve().parents[3]
W=Path(os.environ['NLP_CORRECTION_WORKSPACE']).resolve()
REF=Path(os.environ['NLP_REFERENCE_ROOT']).resolve()
if __name__=='__main__' and '--execute-training' not in sys.argv:
    raise SystemExit('Use scripts/reproduce_corrected.py with explicit isolated workspace and training opt-in.')
sys.path.insert(0,str(W))
from src.phase3_methods import save_json,score_predictions,official_predictions,load_frames
from src.phase3_bootstrap import stratified_weights,resampled_metrics
from src.classification import classification_metrics
from sklearn.metrics import confusion_matrix

def main():
    assert json.loads((W/'results/guardian_neural/execution_status.json').read_text())['status']=='completed'
    classical=pd.read_csv(W/'results/guardian_correction/classical_comparison.csv')
    for method,folder in [('tfidf','tfidf_baseline'),('stylometry','stylometric'),('minilm','transformer_embeddings')]:
        table=classical.loc[classical.method.eq(method)].copy();table['Experiment']=table.protocol.str[-1]
        table.to_csv(W/f'results/{folder}/test_comparison.csv',index=False)
    subprocess.run([sys.executable,'-B',str(W/'scripts/execute_dataset_notebook.py'),'notebooks/10_guardian_neural_results.ipynb'],cwd=W,env={**__import__('os').environ,'MPLBACKEND':'Agg'},check=True)
    old=pd.read_csv(REF/'results/reuters_neural/guardian_reuters_comparison.csv');updated=old.copy();comparison=[]
    display={'tfidf':'TF-IDF + LR','stylometry':'Stylometry + LR','minilm':'Frozen MiniLM + LR','frozen':'Frozen MiniLM + head','partial':'Partial MiniLM','full':'Full MiniLM'}
    summary=pd.read_csv(W/'results/guardian_neural/run_summary.csv')
    for key in ['A','B']:
        for method in display:
            if method in ['tfidf','stylometry','minilm']:
                row=classical.loc[classical.protocol.eq('guardian_'+key)&classical.method.eq(method)].iloc[0]
                accuracy,f1,weighted=row.accuracy,row.macro_f1,row.weighted_f1;selected=row.selected_C
            else:
                row=summary.loc[summary.protocol.eq(key)&summary['mode'].eq(method)].iloc[0]
                accuracy,f1,weighted=row.test_accuracy,row.test_macro_f1,row.test_weighted_f1;selected=row.selected_epoch
            mask=updated.dataset_protocol.eq('Guardian '+key)&updated.method.eq(display[method]);assert mask.sum()==1
            original=old.loc[mask].iloc[0]
            updated.loc[mask,['accuracy_mean','macro_f1_mean','weighted_f1_mean']]=[accuracy,f1,weighted]
            comparison.append(dict(protocol='guardian_'+key,method=method,original_accuracy=original.accuracy_mean,corrected_accuracy=accuracy,delta_accuracy=accuracy-original.accuracy_mean,original_macro_f1=original.macro_f1_mean,corrected_macro_f1=f1,delta_macro_f1=f1-original.macro_f1_mean,selected_C_or_epoch=selected))
    updated.to_csv(W/'results/reuters_neural/guardian_reuters_comparison.csv',index=False)
    pd.DataFrame(comparison).to_csv(W/'results/guardian_correction/original_vs_corrected.csv',index=False)
    # Updated coefficient associations come from the newly selected fitted models.
    coefficients=[];names=pd.read_csv(W/'results/stylometric/feature_descriptions.csv').feature.tolist()
    for key in ['A','B']:
        model=joblib.load(W/f'results/guardian_correction/main/guardian_{key}/stylometry/model.joblib').named_steps['classifier']
        for author,values in zip(model.classes_,model.coef_):
            for feature,value in zip(names,values):coefficients.append(dict(Experiment=key,Author=author,Feature=feature,Coefficient=value))
    pd.DataFrame(coefficients).to_csv(W/'results/guardian_correction/stylometric_coefficients.csv',index=False)
    subprocess.run([sys.executable,'-B',str(HOME/'verification/guardian_correction/scripts/refresh_science.py'),'post','--execute-training'],cwd=HOME,check=True)
    pairs=[]
    for index,key in enumerate(['A','B']):
        protocol='guardian_'+key;frames,labels,_=load_frames(protocol);truth=frames['test'].author.to_numpy();weights=stratified_weights(truth,labels,10000,2027+index)
        for method in display:
            neural=method in ['frozen','partial','full'];current=official_predictions(protocol,method,neural=neural)
            folder=REF/f'results/minilm_finetuning/guardian/{key}/{method}/seed_42/test_evaluation' if neural else REF/'results'/dict(tfidf='tfidf_baseline',stylometry='stylometric',minilm='transformer_embeddings')[method]
            suffix=protocol if neural else key;previous=pd.read_csv(folder/f'test_predictions_{suffix}.csv')
            assert current.record_id.tolist()==previous.record_id.tolist()
            oldboot=resampled_metrics(truth,previous.predicted_author.to_numpy(),labels,weights);newboot=resampled_metrics(truth,current.predicted_label.to_numpy(),labels,weights)
            oldscore=classification_metrics(truth,previous.predicted_author,labels);newscore=classification_metrics(truth,current.predicted_label,labels)
            for metric in ['accuracy','macro_f1']:
                lo,hi=np.quantile(newboot[metric]-oldboot[metric],[.025,.975]);pairs.append(dict(protocol=protocol,method=method,metric=metric,estimate=newscore[metric]-oldscore[metric],ci_low=lo,ci_high=hi,resamples=10000,paired_same_ids=True,exploratory=True))
    pd.DataFrame(pairs).to_csv(W/'results/guardian_correction/correction_paired_uncertainty.csv',index=False)
    # Verify complete corrected outputs from predictions, not rounded display values.
    checks=[]
    for protocol in ['guardian_A','guardian_B']:
        for method in display:
            neural=method in ['frozen','partial','full'];pred=official_predictions(protocol,method,neural=neural);labels=sorted(pred.true_label.unique())
            directory=W/f'results/minilm_finetuning/guardian/{protocol[-1]}/{method}/seed_42/test_evaluation' if neural else W/f'results/guardian_correction/main/{protocol}/{method}'
            metrics=json.loads((directory/'metrics.json').read_text());computed=classification_metrics(pred.true_label,pred.predicted_label,labels)
            for name,value in computed.items():
                if name in metrics:np.testing.assert_allclose(value,metrics[name],atol=1e-14,rtol=1e-12)
            cm=pd.read_csv(directory/(f'confusion_matrix_{protocol}.csv' if neural else 'confusion_matrix.csv'),index_col=0)
            np.testing.assert_array_equal(cm,confusion_matrix(pred.true_label,pred.predicted_label,labels=labels))
            checks.append(dict(protocol=protocol,method=method,articles=len(pred),metrics_match=True,confusion_matches=True))
    save_json(W/'results/guardian_correction/result_verification.json',dict(status='passed',checks=checks))
    destination=Path(os.environ['NLP_CORRECTED_RELEASE']).resolve();assert not destination.exists();destination.mkdir()
    shutil.copytree(W/'results/guardian_correction',destination,dirs_exist_ok=True)
    shutil.copytree(W/'results/minilm_finetuning/guardian',destination/'neural/guardian')
    shutil.copytree(W/'results/guardian_neural',destination/'neural_summary')
    shutil.copytree(W/'results/scientific_analysis_corrected',destination/'science',ignore=shutil.ignore_patterns('local','cache','*.joblib'))
    # Replay uses a full scratch tree; release references canonical Reuters copies.
    for alias in ['science/3B','science/3A/reuters']:
        target=(destination/alias).resolve()
        assert target.is_relative_to(destination.resolve()) and target!=destination.resolve()
        if target.is_dir():shutil.rmtree(target)
    updated.to_csv(destination/'six_configuration_comparison.csv',index=False)
    save_json(destination/'benchmark.json',dict(status='completed',data_version='guardian-authorid-v1',pool_sha256=file_sha(W/'data/guardian_prepared/local/primary_document_pool.jsonl'),completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),uncertain_activity_box='retained with disclosure',historical_results_preserved=True,Reuters_experiments_repeated=0,configuration_path_mapping={'data/guardian_prepared':'data/guardian_prepared_authorid_v1','results/minilm_finetuning/guardian':'results/guardian_authorid_v1/neural/guardian'},reproduction_workspace='Explicit isolated workspace; see replay.json and routing.json',model_selection='Original grids, tie rules, seeds and configurations; corrected validation only; six checkpoints locked before test'))
    print('CORRECTED_RESULTS_EXPORTED_AND_VERIFIED',flush=True)

def file_sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
if __name__=='__main__':main()
