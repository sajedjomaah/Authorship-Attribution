"""Reuters-only orchestration of the historical feature and selection functions.

No neural classification head, backpropagation, or encoder adaptation is used.
"""
import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from src.classification import (classification_metrics, export_evaluation,
    rank_candidates, select_scaled_logistic_regression)
from src.minilm_experiments import file_sha256, load_protocol
from src.stylometric_features import extract_features, feature_descriptions
from src.transformer_embeddings import (MODEL_NAME, MODEL_REVISION,
                                       cached_document_embedding)

METHODS = ["tfidf", "stylometry", "minilm"]
DISPLAY = {"tfidf": "TF-IDF", "stylometry": "Stylometry", "minilm": "Frozen MiniLM"}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def begin_experiment(root):
    """Refuse to overwrite any earlier experiment; read and verify fixed inputs."""
    output = root / "results/reuters_baselines"
    if (output / "run_status.json").exists():
        raise FileExistsError("Reuters results already exist; review saved artifacts instead of retraining.")
    plan = json.loads((root / "configs/reuters_experiments.json").read_text())
    guardian = json.loads((root / "results/tfidf_baseline/run_status.json").read_text())
    assert plan["tfidf"] == guardian["tfidf_config"]
    assert plan["classical_classifier"] == guardian["logistic_regression_config"]
    assert plan["C_candidates"] == guardian["C_candidates"] == [.1, 1., 10.]
    frames, labels, provenance = load_protocol(root, "reuters", ("train", "validation", "test"))
    assert {s: len(f) for s, f in frames.items()} == {"train": 503, "validation": 130, "test": 636}
    assert len(set().union(*(set(f.record_id) for f in frames.values()))) == 1269
    output.mkdir(parents=True, exist_ok=True)
    (output / ".gitignore").write_text("/minilm/cache/\n", encoding="utf-8")
    configuration = dict(**provenance, seed=42, C_candidates=plan["C_candidates"],
        tfidf=plan["tfidf"], logistic_regression=plan["classical_classifier"],
        selection=plan["classical_selection"], scaling=plan["classical_scaling"], labels=labels,
        split_counts={s: len(f) for s, f in frames.items()},
        dataset_caveat="Lexical-reuse candidates were not exhaustively manually adjudicated; conservative flagged-pair exclusion does not rule out unflagged reuse.",
        prior_usage_caveat="Existing Guardian licensing caveat retained in historical comparison; Reuters attribution and preparation documented in docs/REUTERS_PHASE_2B.md.",
        python_version=platform.python_version(), platform=platform.platform(),
        software_versions={p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "scikit-learn", "torch", "transformers", "tokenizers", "joblib", "matplotlib"]},
        source_sha256={p: file_sha256(root / p) for p in ["src/reuters_baselines.py", "src/classification.py", "src/stylometric_features.py", "src/transformer_embeddings.py", "src/experiment_data.py", "src/minilm_experiments.py"]})
    write_json(output / "configuration.json", configuration)
    write_json(output / "run_status.json", dict(status="development", official_neural_runs_started=False,
               encoder_finetuned=False, started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    return output, frames, labels, configuration


def tfidf_features(frames, configuration, output):
    """Identical sklearn defaults/token pattern to Guardian; fit only 503 train texts."""
    began = time.perf_counter()
    settings = {**configuration["tfidf"], "ngram_range": tuple(configuration["tfidf"]["ngram_range"])}
    vectorizer = TfidfVectorizer(**settings)
    matrices = {"train": vectorizer.fit_transform(frames["train"].text)}
    for split in ["validation", "test"]:
        matrices[split] = vectorizer.transform(frames[split].text)
    # Independently verify IDF statistics against training-document frequencies.
    document_frequency = np.asarray((matrices["train"] > 0).sum(axis=0)).ravel()
    np.testing.assert_allclose(vectorizer.idf_, np.log((1+503)/(1+document_frequency))+1)
    metadata = dict(vocabulary_size=len(vectorizer.vocabulary_),
        dimensions={s: list(m.shape) for s, m in matrices.items()},
        token_pattern=vectorizer.token_pattern, analyzer=vectorizer.analyzer,
        fit_split="train", fit_documents=503, extraction_seconds=time.perf_counter()-began)
    output.mkdir(exist_ok=False)
    write_json(output / "feature_metadata.json", metadata)
    joblib.dump(vectorizer, output / "vectorizer.joblib")
    return matrices, metadata


def stylometric_features(frames, root, output):
    began = time.perf_counter()
    descriptions = feature_descriptions()
    historical = json.loads((root / "results/stylometric/run_status.json").read_text())["features"]
    assert descriptions.feature.tolist() == historical and len(historical) == 93
    matrices = {s: pd.DataFrame([extract_features(text) for text in f.text]) for s, f in frames.items()}
    for value in matrices.values():
        assert value.columns.tolist() == historical and np.isfinite(value.to_numpy()).all()
    output.mkdir(exist_ok=False)
    descriptions.to_csv(output / "feature_descriptions.csv", index=False)
    for split, value in matrices.items():
        saved = pd.concat([frames[split][["record_id"]], value], axis=1)
        saved.to_csv(output / f"features_{split}.csv", index=False)
    metadata = dict(feature_count=93, feature_names=historical,
        definitions_sha256=file_sha256(root / "src/stylometric_features.py"),
        dimensions={s: list(m.shape) for s, m in matrices.items()},
        extraction_seconds=time.perf_counter()-began)
    write_json(output / "feature_metadata.json", metadata)
    return matrices, metadata


def minilm_features(frames, root, output):
    """The unchanged Phase 5 encoder/cache implementation; weights stay frozen."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    began = time.perf_counter()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    directory = root / "models/transformer_embeddings" / MODEL_REVISION
    historical = json.loads((root / "results/transformer_embeddings/run_status.json").read_text())
    artifact_hashes = {name: file_sha256(directory / name) for name in historical["model_artifact_sha256"]}
    assert artifact_hashes == historical["model_artifact_sha256"]
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=False, use_safetensors=True)
    model.requires_grad_(False)
    model.eval()
    assert tokenizer.num_special_tokens_to_add(pair=False) == 2
    assert model.config.hidden_size == 384
    def tensor_digest():
        digest = hashlib.sha256()
        for name, tensor in model.state_dict().items():
            digest.update(name.encode()); digest.update(tensor.detach().cpu().numpy().tobytes())
        return digest.hexdigest()
    original_weights = tensor_digest()
    config = json.loads((root / "results/transformer_embeddings/model_configuration.json").read_text())
    # Preserve scientific settings; record the current, unchanged shared extractor identity.
    config["extractor_sha256"] = file_sha256(root / "src/transformer_embeddings.py")
    config["preprocessing_version"] = "reuters-2d1-shared-phase5"
    output.mkdir(exist_ok=False)
    write_json(output / "model_configuration.json", config)
    matrices, diagnostics = {}, []
    for split, frame in frames.items():
        vectors = []
        for index, row in enumerate(frame.itertuples()):
            vector, info = cached_document_embedding(row.record_id, row.text, row.clean_sha256,
                config, output / "cache", tokenizer, model, batch_size=16)
            vectors.append(vector)
            diagnostics.append(dict(record_id=row.record_id, clean_sha256=row.clean_sha256, split=split, **info))
            if (index+1) % 100 == 0 or index+1 == len(frame):
                print(f"Frozen MiniLM {split}: {index+1}/{len(frame)}", flush=True)
        matrix = np.stack(vectors)
        assert matrix.shape == (len(frame), 384) and np.isfinite(matrix).all()
        np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5)
        matrices[split] = pd.DataFrame(matrix)
    assert tensor_digest() == original_weights
    assert not any(p.requires_grad for p in model.parameters())
    assert artifact_hashes == {name: file_sha256(directory / name) for name in artifact_hashes}
    joined = pd.concat(frames.values(), ignore_index=True)
    all_vectors = np.concatenate([m.to_numpy() for m in matrices.values()])
    np.savez_compressed(output / "cache/document_embeddings.npz", record_ids=joined.record_id.to_numpy(dtype=str),
        embeddings=all_vectors, configuration=np.array(json.dumps(config, sort_keys=True)))
    pd.DataFrame(diagnostics).to_csv(output / "embedding_diagnostics.csv", index=False)
    metadata = dict(model=MODEL_NAME, revision=MODEL_REVISION, embedding_dimension=384,
        dimensions={s: list(m.shape) for s, m in matrices.items()}, model_artifact_sha256=artifact_hashes,
        encoder_state_sha256_before=original_weights, encoder_state_sha256_after=tensor_digest(),
        embedding_matrix_sha256=hashlib.sha256(all_vectors.tobytes()).hexdigest(),
        frozen=True, encoder_updated=False, torch_cpu_threads=4, batch_size=16,
        extraction_seconds=time.perf_counter()-began)
    write_json(output / "feature_metadata.json", metadata)
    return matrices, metadata


def select_baseline(method, matrices, frames, labels, config, output):
    """No test rows or labels enter candidate fitting/scoring."""
    began = time.perf_counter()
    if method == "tfidf":
        candidates, fitted = [], {}
        for c in config["C_candidates"]:
            classifier = LogisticRegression(C=c, **config["logistic_regression"])
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                classifier.fit(matrices["train"], frames["train"].author)
            prediction = classifier.predict(matrices["validation"])
            candidates.append(dict(C=c, **classification_metrics(frames["validation"].author, prediction, labels)))
            fitted[c] = classifier
        scores = rank_candidates(candidates, accuracy_tiebreak=True)
        selected_c = float(scores.iloc[0].C)
        winner = fitted[selected_c]
    else:
        data = {s: (matrices[s], frames[s].author) for s in ["train", "validation"]}
        selected = select_scaled_logistic_regression(data, config["C_candidates"],
            config["logistic_regression"], labels, accuracy_tiebreak=(method == "stylometry"))
        winner, selected_c, scores = selected["pipeline"], selected["selected_C"], selected["validation"]
    assert sorted(winner.classes_) == labels
    joblib.dump(winner, output / "classifier.joblib")
    scores.to_csv(output / "validation.csv", index=False)
    selection = dict(method=method, selected_C=selected_c,
        validation_macro_f1=float(scores.iloc[0].macro_f1), validation_accuracy=float(scores.iloc[0].accuracy),
        selection_rule=config["selection"]["minilm_lr" if method == "minilm" else "tfidf_and_stylometry"],
        selection_seconds=time.perf_counter()-began, test_used=False,
        fitted_model_sha256=file_sha256(output / "classifier.joblib"))
    write_json(output / "selection.json", selection)
    write_json(output / "configuration.json", {**config, **selection})
    return winner, selection


def freeze_selections(output, selected):
    """Commit all choices to disk before the first final-test prediction."""
    if set(selected) != set(METHODS):
        raise ValueError("All three baseline selections must be complete before test scoring.")
    lock = output / "selection_lock.json"
    if lock.exists():
        raise FileExistsError("Selection has already been frozen.")
    write_json(lock, dict(selected_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        test_evaluated=False, methods={m: item[1] for m, item in selected.items()}))


def evaluate_baseline(method, classifier, matrix, test, labels, output, root_output):
    """One fixed selected model; exported results independently checked later."""
    lock = json.loads((root_output / "selection_lock.json").read_text())
    assert method in lock["methods"] or method == "dummy"
    if (output / "metrics.json").exists():
        raise FileExistsError("Test results already exist; do not overwrite.")
    output.mkdir(exist_ok=True)
    if method != "dummy":
        assert file_sha256(output / "classifier.joblib") == lock["methods"][method]["fitted_model_sha256"]
    began = time.perf_counter()
    prediction_path = output / "test_predictions_reuters.csv"
    resumed = prediction_path.exists()
    if resumed:
        saved = pd.read_csv(prediction_path)
        pd.testing.assert_frame_equal(saved[["record_id", "author"]], test[["record_id", "author"]].reset_index(drop=True))
        predicted = saved.predicted_author.to_numpy()
    else:
        predicted = classifier.predict(matrix)
    metrics = dict(**classification_metrics(test.author, predicted, labels),
        weighted_f1=f1_score(test.author, predicted, labels=labels, average="weighted", zero_division=0),
        correct_predictions=int(np.sum(test.author.to_numpy() == predicted)), test_articles=len(test))
    if resumed:
        cm = pd.read_csv(output / "confusion_matrix_reuters.csv", index_col=0).to_numpy()
        np.testing.assert_array_equal(cm, confusion_matrix(test.author, predicted, labels=labels))
    else:
        _, cm = export_evaluation(test, predicted, labels, output, "reuters")
    import matplotlib
    matplotlib.use("Agg")  # The lightweight IPython runner has no GUI event loop.
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig, ax = plt.subplots(figsize=(12, 10))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, xticks_rotation=90, colorbar=False)
    fig.tight_layout(); fig.savefig(output / "confusion_matrix.png", dpi=140); plt.close(fig)
    metrics["test_evaluation_seconds"] = time.perf_counter()-began
    metrics["resumed_from_saved_predictions"] = resumed
    write_json(output / "metrics.json", metrics)
    return metrics


def dummy_baseline(training, test, labels, output, root_output):
    # A deterministic majority class uses only training labels; ties follow sklearn class order.
    classifier = DummyClassifier(strategy="most_frequent", random_state=42)
    began = time.perf_counter()
    classifier.fit(np.zeros((len(training), 1)), training.author)
    output.mkdir(exist_ok=False)
    joblib.dump(classifier, output / "classifier.joblib")
    write_json(output / "configuration.json", dict(strategy="most_frequent", seed=42,
        fit_split="train", training_documents=len(training), training_majority_author=str(classifier.predict([[0]])[0]),
        fitting_seconds=time.perf_counter()-began))
    return evaluate_baseline("dummy", classifier, np.zeros((len(test), 1)), test, labels, output, root_output)


def verify_saved_evaluation(directory, labels, expected_rows):
    """Independent sklearn calculations from exported ID-aligned predictions."""
    predictions = pd.read_csv(directory / "test_predictions_reuters.csv")
    expected = expected_rows[["record_id", "author"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(predictions[["record_id", "author"]], expected)
    assert predictions.record_id.is_unique and predictions.predicted_author.isin(labels).all()
    metrics = json.loads((directory / "metrics.json").read_text())
    precision, recall, macro_f1, _ = precision_recall_fscore_support(predictions.author,
        predictions.predicted_author, labels=labels, average="macro", zero_division=0)
    expected_metrics = dict(accuracy=accuracy_score(predictions.author, predictions.predicted_author),
        macro_f1=macro_f1, macro_precision=precision, macro_recall=recall,
        weighted_f1=f1_score(predictions.author, predictions.predicted_author, average="weighted"))
    for name, value in expected_metrics.items():
        np.testing.assert_allclose(metrics[name], value, atol=1e-14)
    cm = confusion_matrix(predictions.author, predictions.predicted_author, labels=labels)
    saved_cm = pd.read_csv(directory / "confusion_matrix_reuters.csv", index_col=0)
    assert saved_cm.index.tolist() == saved_cm.columns.tolist() == labels
    np.testing.assert_array_equal(cm, saved_cm.to_numpy())
    assert int(cm.trace()) == metrics["correct_predictions"]
    assert int(cm.sum()) == len(expected_rows) == metrics["test_articles"]
    report = pd.read_csv(directory / "per_author_reuters.csv", index_col=0)
    values = precision_recall_fscore_support(predictions.author, predictions.predicted_author,
                                            labels=labels, zero_division=0)
    np.testing.assert_allclose(report.loc[labels].to_numpy(), np.asarray(values).T, atol=1e-14)
    return dict(articles=len(predictions), correct_predictions=int(cm.trace()), metrics_match=True,
                confusion_matches=True, per_author_matches=True)


def comparison_table(root, reuters_metrics, selections):
    rows = []
    historical = {"tfidf": "tfidf_baseline", "stylometry": "stylometric", "minilm": "transformer_embeddings"}
    for method in METHODS:
        table = pd.read_csv(root / "results" / historical[method] / "test_comparison.csv")
        for row in table.itertuples():
            predictions = pd.read_csv(root / "results" / historical[method] / f"test_predictions_{row.Experiment}.csv")
            rows.append(dict(dataset_protocol=f"Guardian {row.Experiment}", representation=DISPLAY[method],
                selected_C=row.selected_C, accuracy=row.accuracy, macro_f1=row.macro_f1,
                weighted_f1=f1_score(predictions.author, predictions.predicted_author, average="weighted"),
                correct_predictions=int((predictions.author==predictions.predicted_author).sum()), test_articles=len(predictions)))
        measured = reuters_metrics[method]
        rows.append(dict(dataset_protocol="Reuters", representation=DISPLAY[method],
            selected_C=selections[method][1]["selected_C"], **{k: measured[k] for k in
            ["accuracy", "macro_f1", "weighted_f1", "correct_predictions", "test_articles"]}))
    return pd.DataFrame(rows)
