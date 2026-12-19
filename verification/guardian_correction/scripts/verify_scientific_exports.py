"""Verify all refreshed numerical evaluations, including unchanged reused Reuters rows."""
from pathlib import Path
import sys,json,hashlib
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix,classification_report
ROOT=Path(__file__).resolve().parents[3];W=ROOT/'verification/guardian_correction/local/workspace';sys.path.insert(0,str(W))
from src.classification import classification_metrics
checks=[]
for path in (W/'results/scientific_analysis_corrected').rglob('metrics.json'):
    directory=path.parent
    if not (directory/'predictions.csv').exists():continue
    prediction=pd.read_csv(directory/'predictions.csv');selection=json.loads((directory/'selection.json').read_text());labels=selection['labels']
    assert not selection['test_used'];metrics=json.loads(path.read_text());computed=classification_metrics(prediction.true_label,prediction.predicted_label,labels)
    for key,value in computed.items():
        if key in metrics:np.testing.assert_allclose(value,metrics[key],atol=1e-14,rtol=1e-12)
    np.testing.assert_array_equal(pd.read_csv(directory/'confusion_matrix.csv',index_col=0),confusion_matrix(prediction.true_label,prediction.predicted_label,labels=labels))
    report=pd.DataFrame(classification_report(prediction.true_label,prediction.predicted_label,labels=labels,output_dict=True,zero_division=0)).T
    pd.testing.assert_frame_equal(pd.read_csv(directory/'classification_report.csv',index_col=0),report,check_dtype=False,atol=1e-12,rtol=1e-10)
    train=pd.read_csv(directory/'training_ids.csv');assert not set(train.record_id)&set(prediction.record_id)
    checks.append(dict(run=directory.relative_to(W/'results/scientific_analysis_corrected').as_posix(),metrics_match=True,report_matches=True,confusion_matches=True,train_test_disjoint=True,test_not_used_for_selection=True))
assert len(checks)>20
(ROOT/'verification/phase5/scientific_export_verification.json').write_text(json.dumps({'status':'passed','evaluations':len(checks),'checks':checks},indent=2)+'\n',encoding='utf-8');print('Verified scientific numerical exports',len(checks))
