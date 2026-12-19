"""Explicit current-result routing; historical modules keep their original defaults."""
import json
from pathlib import Path
import pandas as pd
from src.experiment_data import load_prepared_files,attach_texts
from src.minilm_experiments import file_sha256,load_protocol

def corrected_directory(root):
    directory=Path(root)/'results/guardian_authorid_v1'
    marker=directory/'benchmark.json'
    return directory if marker.is_file() and json.loads(marker.read_text(encoding='utf-8')).get('status')=='completed' else None

def load_current_protocol(root,protocol,splits=('train','validation')):
    """Use the approved corrected Guardian version only after a complete release."""
    directory=corrected_directory(root)
    if directory is None or not protocol.startswith('guardian'):
        return load_protocol(root,protocol,splits)
    prepared=Path(root)/'data/guardian_prepared_authorid_v1'
    summary=json.loads((prepared/'summary.json').read_text(encoding='utf-8'))
    for relative,expected in summary['artifact_sha256'].items():
        if file_sha256(prepared/relative)!=expected:raise ValueError('Corrected prepared input hash mismatch: '+relative)
    pool,manifests=load_prepared_files(prepared/'local/primary_document_pool.jsonl',{protocol:prepared/f'manifests/experiment_{protocol[-1]}.csv'})
    manifest=manifests[protocol];labels=sorted(manifest.author.unique())
    assert len(labels)==13 and manifest.record_id.is_unique
    assert manifest.groupby('split').size().to_dict()=={'train':97,'validation':78,'test':109}
    joined=attach_texts(manifest.loc[manifest.split.isin(splits)].reset_index(drop=True),pool,protocol)
    frames={split:joined.loc[joined.split.eq(split)].reset_index(drop=True) for split in splits}
    return frames,labels,dict(data_version='guardian-authorid-v1',input_sha256=summary['corrected_pool_sha256'])

def current_predictions(root,protocol,method,neural=False,seed=42):
    directory=corrected_directory(root)
    if directory is None or not protocol.startswith('guardian'):
        from src.phase3_methods import official_predictions
        return official_predictions(protocol,method,neural=neural,seed=seed)
    if neural:
        path=directory/f'neural/guardian/{protocol[-1]}/{method}/seed_{seed}/test_evaluation/test_predictions_{protocol}.csv'
        result=pd.read_csv(path).rename(columns={'author':'true_label','predicted_author':'predicted_label'})
    else:result=pd.read_csv(directory/f'main/{protocol}/{method}/predictions.csv')
    return result[['record_id','true_label','predicted_label']]
