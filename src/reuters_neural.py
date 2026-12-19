"""Verified reuse of the Reuters Phase 2D.1 frozen cache; no training logic."""
import hashlib
import json
import numpy as np
import pandas as pd
from src.minilm_experiments import file_sha256
from src.transformer_embeddings import MODEL_REVISION


def verified_reuters_embeddings(root, frame):
    directory = root / "results/reuters_baselines"
    configuration = json.loads((directory / "configuration.json").read_text())
    for relative, expected in configuration["input_sha256"].items():
        if file_sha256(root / relative) != expected:
            raise ValueError("Reuters cache input provenance differs.")
    metadata = json.loads((directory / "minilm/feature_metadata.json").read_text())
    config = json.loads((directory / "minilm/model_configuration.json").read_text())
    if config["revision"] != MODEL_REVISION or config["content_token_limit"] != 254 or config["max_sequence_length"] != 256:
        raise ValueError("Reuters cache uses incompatible encoder/chunking.")
    model = root / "models/transformer_embeddings" / MODEL_REVISION
    for relative, expected in metadata["model_artifact_sha256"].items():
        if file_sha256(model / relative) != expected:
            raise ValueError("Reuters cache model/tokenizer differs.")
    completed = json.loads((directory / "completion.json").read_text())
    diagnostic_path = directory / "minilm/embedding_diagnostics.csv"
    relative = str(diagnostic_path.relative_to(root))
    if file_sha256(diagnostic_path) != completed["output_sha256"][relative]:
        raise ValueError("Reuters embedding ID/text provenance changed.")
    diagnostics = pd.read_csv(diagnostic_path)
    with np.load(directory / "minilm/cache/document_embeddings.npz", allow_pickle=False) as saved:
        ids, vectors = saved["record_ids"], saved["embeddings"]
        if json.loads(str(saved["configuration"].item())) != config:
            raise ValueError("Reuters aggregate cache configuration differs.")
    if vectors.shape != (1269, 384) or len(set(ids)) != 1269 or ids.tolist() != diagnostics.record_id.tolist():
        raise ValueError("Reuters embedding identities/dimensions differ.")
    if hashlib.sha256(vectors.tobytes()).hexdigest() != metadata["embedding_matrix_sha256"]:
        raise ValueError("Reuters embedding matrix hash differs.")
    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite cached embeddings.")
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    text_hashes = diagnostics.set_index("record_id").clean_sha256
    if not frame.record_id.is_unique or not frame.clean_sha256.reset_index(drop=True).eq(text_hashes.reindex(frame.record_id).reset_index(drop=True)).all():
        raise ValueError("Requested Reuters document identities or text hashes differ.")
    by_id = dict(zip(ids, vectors))
    return {record_id: by_id[record_id] for record_id in frame.record_id}
