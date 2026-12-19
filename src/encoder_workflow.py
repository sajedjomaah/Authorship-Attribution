"""Shared model loading and document iteration; scientific extraction is unchanged."""
import numpy as np
import pandas as pd

MODEL_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "vocab.txt", "sentence_bert_config.json",
               "config_sentence_transformers.json", "modules.json", "1_Pooling/config.json", "README.md"]


def load_frozen_encoder(model_name, revision, directory, device):
    """Load the pinned tokenizer/backbone, without remote Python execution."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer

    if not all((directory / name).is_file() for name in MODEL_FILES):
        snapshot_download(model_name, revision=revision, local_dir=str(directory),
                          cache_dir=str(directory.parent / ".hub"), allow_patterns=MODEL_FILES)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    encoder = AutoModel.from_pretrained(directory, local_files_only=True,
                                        trust_remote_code=False, use_safetensors=True).to(device)
    encoder.eval()
    encoder.requires_grad_(False)
    return tokenizer, encoder


def collect_document_embeddings(pool, config, cache, tokenizer, encoder, encode_cached, batch_size):
    """Reuse the original cache function or MPNet adapter in unchanged pool order."""
    vectors, diagnostics = [], []
    for index, row in enumerate(pool.itertuples(index=False), start=1):
        vector, info = encode_cached(row.record_id, row.text, row.clean_sha256,
            config, cache, tokenizer, encoder, batch_size=batch_size)
        vectors.append(vector)
        diagnostics.append({"record_id": row.record_id, "clean_sha256": row.clean_sha256, **info})
        if index % 50 == 0:
            print(f"Encoded/loaded {index}/{len(pool)} articles.")
    return np.vstack(vectors), pd.DataFrame(diagnostics)
