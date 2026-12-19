"""Fixed dataset protocols and separate entry points for training and final testing."""
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from src.classification import export_evaluation
from src.experiment_data import attach_texts, load_prepared_files
from src.minilm_classifier import load_classifier, tokenize_document
from src.minilm_training import evaluate_documents, fit, restore_checkpoint
from src.transformer_embeddings import MODEL_REVISION

PROTOCOLS = {
    "guardian_A": ("guardian", "A", "guardian_prepared", "experiment_A.csv"),
    "guardian_B": ("guardian", "B", "guardian_prepared", "experiment_B.csv"),
    "reuters": ("reuters", "official", "reuters_prepared", "reuters_13.csv"),
}


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_protocol(root, protocol, splits=("train", "validation")):
    """Verify prepared hashes and join only requested splits; no new allocations."""
    dataset, name, prepared_name, filename = PROTOCOLS[protocol]
    prepared = root / "data" / prepared_name
    summary = json.loads((prepared / "summary.json").read_text())
    for relative, expected in summary["artifact_sha256"].items():
        path = prepared / relative.replace("\\", "/")
        if file_sha256(path) != expected:
            raise ValueError(f"Prepared input hash mismatch: {path}")
    pool_path, manifest_path = prepared / "local/primary_document_pool.jsonl", prepared / "manifests" / filename
    pool, manifests = load_prepared_files(pool_path, {protocol: manifest_path})
    manifest = manifests[protocol]
    if not manifest.record_id.is_unique or not manifest.split.isin(["train", "validation", "test"]).all():
        raise ValueError("Invalid fixed manifest assignments.")
    labels = sorted(manifest.author.unique())
    if len(labels) != 13 or not manifest.groupby("split").author.nunique().eq(13).all():
        raise ValueError("Expected 13 candidate authors in every split.")
    if dataset == "reuters":
        assert manifest.loc[manifest.split.eq("test"), "original_partition"].eq("C50test").all()
        assert manifest.loc[manifest.split.ne("test"), "original_partition"].eq("C50train").all()
        assert json.loads((prepared / "author_labels.json").read_text()) == {label: i for i, label in enumerate(labels)}
    chosen = manifest.loc[manifest.split.isin(splits)].reset_index(drop=True)
    joined = attach_texts(chosen, pool, protocol)
    frames = {split: joined.loc[joined.split.eq(split)].reset_index(drop=True) for split in splits}
    provenance = dict(dataset=dataset, protocol=name, protocol_key=protocol,
        input_sha256={str(path.relative_to(root)): file_sha256(path) for path in [pool_path, manifest_path, prepared / "summary.json"]})
    return frames, labels, provenance


def prepare_documents(frame, tokenizer, labels, frozen_embeddings=None):
    label_to_id = {label: index for index, label in enumerate(labels)}
    if len(label_to_id) != 13 or frame.record_id.duplicated().any():
        raise ValueError("Invalid label mapping or duplicate document IDs.")
    documents = []
    for row in frame.itertuples():
        if row.author not in label_to_id:
            raise ValueError(f"Unknown author: {row.author}")
        document = (dict(embedding=frozen_embeddings[row.record_id]) if frozen_embeddings is not None
                    else tokenize_document(row.text, tokenizer))
        documents.append(dict(record_id=row.record_id, author=row.author, label=label_to_id[row.author],
                              split=row.split, document=document))
    return documents


def verified_guardian_embeddings(root, frame):
    """Read-only reuse: verify identities/configuration, original weights and matrix hash."""
    directory = root / "results/transformer_embeddings"
    status = json.loads((directory / "run_status.json").read_text())
    config = json.loads((directory / "model_configuration.json").read_text())
    if config["revision"] != MODEL_REVISION or config["content_token_limit"] != 254 or config["max_sequence_length"] != 256:
        raise ValueError("Frozen embedding configuration does not match this classifier.")
    weights = root / "models/transformer_embeddings" / MODEL_REVISION / "model.safetensors"
    for relative, expected in status["model_artifact_sha256"].items():
        if file_sha256(weights.parent / relative) != expected:
            raise ValueError("Model/tokenizer artifacts differ from the frozen cache source.")
    with np.load(directory / "cache/document_embeddings.npz", allow_pickle=False) as saved:
        ids, vectors = saved["record_ids"], saved["embeddings"]
        if json.loads(str(saved["configuration"].item())) != config:
            raise ValueError("Cache configuration mismatch.")
    if file_sha256(root / "data/guardian_prepared/local/primary_document_pool.jsonl") != status["input_sha256"]["data\\guardian_prepared\\local\\primary_document_pool.jsonl"]:
        raise ValueError("Cached article pool identity differs.")
    if hashlib.sha256(vectors.tobytes()).hexdigest() != status["embedding_matrix_sha256"]:
        raise ValueError("Embedding matrix hash mismatch.")
    if len(set(ids)) != len(ids) or vectors.shape != (284, 384) or not np.isfinite(vectors).all():
        raise ValueError("Invalid frozen embedding matrix.")
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    by_id = dict(zip(ids, vectors))
    return {record_id: by_id[record_id] for record_id in frame.record_id}


def experiment_configuration(root, protocol, mode, seed, output_root=None):
    plan = json.loads((root / "configs/minilm_finetuning.json").read_text())
    permitted = plan["protocols"][protocol]["seeds"]
    if seed not in permitted or mode not in plan["modes"]:
        raise ValueError("This run is outside the 15-run matrix.")
    dataset, name, _, _ = PROTOCOLS[protocol]
    configuration = {**plan["defaults"], "dataset": dataset, "protocol": name,
                     "protocol_key": protocol, "mode": mode, "seed": seed, "run_kind": "official"}
    output = (Path(output_root) if output_root else root / "results/minilm_finetuning") / dataset / name / mode / f"seed_{seed}"
    return configuration, output


def run_training(root, protocol, mode, seed, output_root=None, frozen_cache=False, **overrides):
    """Explicit future training entry point; never invoked by the Phase 2C notebook."""
    config, output = experiment_configuration(root, protocol, mode, seed, output_root)
    if output.exists():
        raise FileExistsError(f"Run directory already exists: {output}")
    allowed = {"encoder_lr", "head_lr", "max_epochs", "accumulation", "patience"}
    if set(overrides) - allowed:
        raise ValueError("Unknown training override.")
    config.update(overrides)
    if frozen_cache and (mode != "frozen" or not protocol.startswith("guardian")):
        raise ValueError("Verified historical cache reuse is available only for frozen Guardian runs.")
    frames, labels, provenance = load_protocol(root, protocol)
    model = load_classifier(root, mode, seed, config["chunk_batch_size"])
    all_rows = pd.concat(frames.values(), ignore_index=True)
    cached = verified_guardian_embeddings(root, all_rows) if frozen_cache else None
    documents = {split: prepare_documents(frame, model.tokenizer, labels, cached) for split, frame in frames.items()}
    config.update(provenance)
    config["frozen_cache"] = frozen_cache
    config["model_weights_sha256"] = file_sha256(root / "models/transformer_embeddings" / MODEL_REVISION / "model.safetensors")
    config["software_versions"] = {name: importlib.metadata.version(name) for name in ["torch", "transformers", "tokenizers", "safetensors", "numpy", "pandas", "scikit-learn"]}
    config["python_version"] = platform.python_version()
    config["platform"] = platform.platform()
    config["source_sha256"] = {name: file_sha256(root / "src" / name) for name in
                              ["minilm_classifier.py", "minilm_training.py", "minilm_experiments.py"]}
    return fit(model, documents["train"], documents["validation"], labels, config, output)


def evaluate_test_run(root, run_directory):
    """Separate final-test action after validation-selected checkpoint restoration."""
    output = Path(run_directory)
    config = json.loads((output / "configuration.json").read_text())
    status = json.loads((output / "status.json").read_text())
    if status["status"] != "training_completed_test_not_evaluated" or status["test_evaluated"]:
        raise ValueError("A completed, untested run is required.")
    checkpoint = output / "best_checkpoint.pt"
    if file_sha256(checkpoint) != status["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash mismatch.")
    for relative, expected in config["input_sha256"].items():
        if file_sha256(root / relative) != expected:
            raise ValueError("Dataset or manifest differs from training.")
    weights = root / "models/transformer_embeddings" / MODEL_REVISION / "model.safetensors"
    if file_sha256(weights) != config["model_weights_sha256"]:
        raise ValueError("Pretrained model weights differ from training.")
    frames, labels, _ = load_protocol(root, config["protocol_key"], splits=("test",))
    if labels != config["labels"]:
        raise ValueError("Author mapping differs from training.")
    model = load_classifier(root, config["mode"], config["seed"], config["chunk_batch_size"])
    restore_checkpoint(model, checkpoint)
    cached = verified_guardian_embeddings(root, frames["test"]) if config["frozen_cache"] else None
    documents = prepare_documents(frames["test"], model.tokenizer, labels, cached)
    metrics, predictions = evaluate_documents(model, documents, labels)
    evaluation = output / "test_evaluation"
    evaluation.mkdir(exist_ok=False)
    report, cm = export_evaluation(predictions, predictions.predicted_author, labels, evaluation, config["protocol_key"])
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(12, 10))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, xticks_rotation=90, colorbar=False)
    fig.tight_layout()
    fig.savefig(evaluation / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    (evaluation / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    status.update(status="completed", test_evaluated=True)
    (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    return metrics
