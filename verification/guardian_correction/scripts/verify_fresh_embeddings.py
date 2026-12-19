"""Fresh encoder checks are separate from cached historical notebook execution."""
from pathlib import Path
import sys,json,gc
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer,AutoModel
ROOT=Path(__file__).resolve().parents[3];REF=ROOT/'verification/phase5/local/reference';sys.path.insert(0,str(REF))
from src.transformer_embeddings import encode_document
from src.mpnet_embeddings import encode_document as mpnet_encode
pool=pd.read_json(REF/'data/guardian_prepared/local/primary_document_pool.jsonl',lines=True).sort_values('record_id').set_index('record_id')
torch.set_num_threads(4);torch.manual_seed(42);torch.use_deterministic_algorithms(True)
checks=[]
for folder,encode,n in [('transformer_embeddings',encode_document,3),('mpnet_embeddings',mpnet_encode,1)]:
    config=json.loads((REF/f'results/{folder}/model_configuration.json').read_text());directory=REF/'models'/folder/config['revision']
    tokenizer=AutoTokenizer.from_pretrained(directory,local_files_only=True);model=AutoModel.from_pretrained(directory,local_files_only=True,use_safetensors=True);model.requires_grad_(False);model.eval()
    with np.load(REF/f'results/{folder}/cache/document_embeddings.npz',allow_pickle=False) as cache:old=dict(zip(cache['record_ids'],cache['embeddings']))
    for rid in list(pool.index)[:n]:
        value,info=encode(pool.at[rid,'text'],tokenizer,model,config['content_token_limit'],config['max_sequence_length'],batch_size=4)
        np.testing.assert_allclose(value,old[rid],atol=2e-6,rtol=2e-5)
        checks.append(dict(model=folder,record_id=rid,max_absolute_difference=float(np.max(np.abs(value-old[rid]))),tolerance_atol=2e-6,tolerance_rtol=2e-5,fresh_inference=True,**info))
    del model;gc.collect()
(ROOT/'verification/phase5/fresh_encoder_verification.json').write_text(json.dumps({'status':'passed','checks':checks,'scope':'Three original MiniLM and one original historical MPNet complete articles; not a full fresh corpus re-encoding'},indent=2)+'\n',encoding='utf-8')
print('Fresh encoder checks passed',len(checks))
