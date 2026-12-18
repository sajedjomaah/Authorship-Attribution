"""Frozen MiniLM inference on complete documents with configuration-keyed caching."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def split_token_ids(token_ids, content_limit):
    """Non-overlapping slices cover each token once, including a short last slice."""
    if content_limit < 1:
        raise ValueError("No space remains for article tokens.")
    if not token_ids:
        raise ValueError("Empty tokenized article: no document embedding is defined.")
    return [token_ids[start:start + content_limit]
            for start in range(0, len(token_ids), content_limit)]


def weighted_document_embedding(chunk_vectors, token_counts):
    """Token-weight normalized chunk vectors, then L2-normalize the document."""
    vectors = np.asarray(chunk_vectors, dtype=np.float64)
    weights = np.asarray(token_counts, dtype=np.float64)
    if vectors.ndim != 2 or len(vectors) != len(weights) or not np.all(weights > 0):
        raise ValueError("Invalid chunks or weights.")
    vector = np.average(vectors, axis=0, weights=weights)
    norm = np.linalg.norm(vector)
    if not np.isfinite(vector).all() or norm <= 0:
        raise ValueError("Invalid document embedding.")
    return (vector / norm).astype(np.float32)


def encode_document(text, tokenizer, model, content_limit, max_length, batch_size=16):
    """No decoding/re-tokenization, truncation, fine-tuning, overlap or label input."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Missing/blank article text; do not silently embed it.")
    tokens = tokenizer(text, add_special_tokens=False, truncation=False,
                       return_attention_mask=False, return_token_type_ids=False,
                       verbose=False)["input_ids"]
    chunks = split_token_ids(tokens, content_limit)
    vectors = []
    device = next(model.parameters()).device
    model.eval()
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("Encoder parameters must be frozen before inference.")
    with torch.inference_mode():
        for start in range(0, len(chunks), batch_size):
            prepared = [tokenizer.prepare_for_model(
                chunk, add_special_tokens=True, truncation=False,
                return_attention_mask=True, return_token_type_ids=True)
                for chunk in chunks[start:start + batch_size]]
            if any(len(item["input_ids"]) > max_length for item in prepared):
                raise ValueError("Chunk exceeds model sequence limit.")
            batch = tokenizer.pad(prepared, padding=True, return_tensors="pt")
            batch = {key: value.to(device) for key, value in batch.items()}
            output = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(output.dtype)
            pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.append(pooled.cpu().numpy())
    embedding = weighted_document_embedding(np.concatenate(vectors), list(map(len, chunks)))
    return embedding, {
        "token_count": len(tokens), "chunk_count": len(chunks),
        "min_chunk_tokens": min(map(len, chunks)),
        "max_chunk_tokens": max(map(len, chunks)),
    }


def cached_document_embedding(record_id, text, clean_sha256, config, cache_dir,
                              tokenizer, model, batch_size=16):
    """Invalidate on record/text/config changes; cache has no author/split metadata."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if digest != clean_sha256:
        raise ValueError(f"Text hash mismatch for {record_id}")
    identity = {"record_id": record_id, "clean_sha256": digest, "config": config}
    serialized = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    key = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    path = Path(cache_dir) / f"{key}.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["identity"].item()) != serialized:
                raise ValueError("Cache identity mismatch.")
            vector = saved["embedding"]
            info = json.loads(str(saved["diagnostics"].item()))
        if vector.shape != (config["embedding_dimension"],) or not np.isfinite(vector).all():
            raise ValueError("Invalid embedding cache; stop for inspection.")
        if not np.isclose(np.linalg.norm(vector), 1, atol=1e-5):
            raise ValueError("Cached document embedding is not normalized.")
        return vector, {**info, "cache_hit": True, "cache_key": key}
    vector, info = encode_document(text, tokenizer, model, config["content_token_limit"],
                                   config["max_sequence_length"], batch_size=batch_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Each article is independently reusable if a later inference is interrupted.
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, embedding=vector, identity=np.array(serialized),
                        diagnostics=np.array(json.dumps(info, sort_keys=True)))
    temporary.replace(path)
    return vector, {**info, "cache_hit": False, "cache_key": key}
