"""Read-only CPU replay of original checkpoints and full saved-metric verification."""
from pathlib import Path
import sys,json,time,gc
import numpy as np
import pandas as pd
HOME=Path(__file__).resolve().parents[3];ROOT=HOME/'verification/phase5/local/reference'
sys.path.insert(0,str(ROOT))
from src.minilm_experiments import load_protocol,prepare_documents,file_sha256
from src.minilm_classifier import load_classifier,parameter_counts
from src.minilm_training import restore_checkpoint,evaluate_documents
from src.classification import classification_metrics
from sklearn.metrics import f1_score,confusion_matrix
out=[];started=time.perf_counter()
for checkpoint in sorted((ROOT/'results/minilm_finetuning').rglob('best_checkpoint.pt')):
    directory=checkpoint.parent;config=json.loads((directory/'configuration.json').read_text());protocol=config['protocol_key']
    frames,labels,_=load_protocol(ROOT,protocol,('test',));frame=frames['test']
    saved=pd.read_csv(directory/f'test_evaluation/test_predictions_{protocol}.csv');assert saved.record_id.tolist()==frame.record_id.tolist()
    metrics=json.loads((directory/'test_evaluation/metrics.json').read_text());computed=classification_metrics(saved.author,saved.predicted_author,labels)
    for key,value in computed.items():
        if key in metrics:np.testing.assert_allclose(value,metrics[key],atol=1e-14,rtol=1e-12)
    cm=pd.read_csv(directory/f'test_evaluation/confusion_matrix_{protocol}.csv',index_col=0)
    np.testing.assert_array_equal(cm.to_numpy(),confusion_matrix(saved.author,saved.predicted_author,labels=labels))
    model=load_classifier(ROOT,config['mode'],config['seed'],config['chunk_batch_size']);assert parameter_counts(model)==config['parameter_counts']
    restored=restore_checkpoint(model,checkpoint)
    example=frame.iloc[:1];documents=prepare_documents(example,model.tokenizer,labels)
    _,prediction=evaluate_documents(model,documents,labels);assert prediction.predicted_author.iloc[0]==saved.predicted_author.iloc[0]
    out.append(dict(run=str(directory.relative_to(ROOT)),checkpoint_sha256=file_sha256(checkpoint),selected_epoch=restored['epoch'],full_saved_metrics_and_confusion_exact=True,cpu_replayed_documents=1,cpu_prediction_matches=True,labels_verified=True,parameter_counts_verified=True))
    print('Verified original checkpoint',directory.relative_to(ROOT),flush=True)
    del model;gc.collect()
report=dict(status='passed',runs=out,checkpoint_count=len(out),elapsed_seconds=time.perf_counter()-started,independent_training_repeated=False,full_test_inference_repeated=False,scope='All saved predictions/metrics/confusion entries; one real held-out CPU inference per original checkpoint')
assert len(out)==15
(HOME/'verification/phase5/checkpoint_verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
