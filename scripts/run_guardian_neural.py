"""Six approved Guardian runs, sequentially; all selections locked before testing.

Default is plan-only. --execute runs the complete matrix. Child stages are used
only by this coordinator, with separate process memory measurements and logs.
The verified Phase 2C training/model implementation is imported unchanged.
"""
import argparse
import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SUMMARY = ROOT / "results/guardian_neural"
MATRIX = [(protocol, mode) for protocol in ["guardian_A", "guardian_B"]
          for mode in ["frozen", "partial", "full"]]
EXPECTED = {"frozen": 5005, "partial": 3553933, "full": 22570381}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def run_directory(protocol, mode):
    from src.minilm_experiments import experiment_configuration
    config, output = experiment_configuration(ROOT, protocol, mode, 42)
    approved = dict(encoder_lr=2e-5, head_lr=.001, weight_decay=.01, max_epochs=5,
                    patience=2, accumulation=4, chunk_batch_size=4, device="cpu", dtype="float32")
    assert all(config[k] == v for k, v in approved.items())
    assert (protocol, mode) in MATRIX and config["seed"] == 42
    return config, output


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()


def training_child(protocol, mode):
    import torch
    from src.minilm_classifier import load_classifier, parameter_counts
    from src.minilm_experiments import file_sha256, load_protocol, run_training
    config, output = run_directory(protocol, mode)
    if output.exists():
        raise FileExistsError(f"Official output already exists: {output}")
    frames, labels, provenance = load_protocol(ROOT, protocol)
    assert [len(frames[s]) for s in ["train", "validation"]] == [97, 78]
    assert len(labels) == 13
    historical = json.loads((ROOT / "results/transformer_embeddings/run_status.json").read_text())
    from src.transformer_embeddings import MODEL_REVISION
    model_directory = ROOT / "models/transformer_embeddings" / MODEL_REVISION
    assert all(file_sha256(model_directory / name) == digest for name, digest in historical["model_artifact_sha256"].items())
    model = load_classifier(ROOT, mode, 42, config["chunk_batch_size"])
    counts = parameter_counts(model)
    assert counts["total"] == 22570381 and counts["trainable"] == EXPECTED[mode]
    frozen_hashes, trainable_hashes = {}, {}
    for name, parameter in model.named_parameters():
        expected = name.startswith("head.") or mode == "full" or (mode == "partial" and name.startswith(("encoder.encoder.layer.4.", "encoder.encoder.layer.5.")))
        assert parameter.requires_grad == expected, name
        (trainable_hashes if expected else frozen_hashes)[name] = tensor_sha(parameter)
    head_hash = hashlib.sha256(b"".join(model.head.state_dict()[k].detach().numpy().tobytes()
                                     for k in ["weight", "bias"])).hexdigest()
    preflight = dict(verified_utc=utc(), protocol=protocol, mode=mode, seed=42,
        parameter_counts=counts, initial_head_sha256=head_hash, labels=labels,
        input_sha256=provenance["input_sha256"], frozen_parameter_sha256=frozen_hashes,
        trainable_parameter_sha256=trainable_hashes, frozen_cache=(mode == "frozen"))
    write_json(SUMMARY / "logs" / f"{protocol}_{mode}_preflight.json", preflight)
    del model
    gc.collect()
    print("PREFLIGHT", protocol, mode, counts, "head", head_hash, flush=True)
    started = time.perf_counter()
    status, history = run_training(ROOT, protocol, mode, 42, frozen_cache=(mode == "frozen"))
    checkpoint = torch.load(output / "best_checkpoint.pt", map_location="cpu", weights_only=True)
    assert all(torch.isfinite(t).all() for t in checkpoint["state_dict"].values())
    frozen_unchanged = all(tensor_sha(checkpoint["state_dict"][name]) == digest for name, digest in frozen_hashes.items())
    assert frozen_unchanged
    changed = [name for name, digest in trainable_hashes.items() if tensor_sha(checkpoint["state_dict"][name]) != digest]
    assert any(name.startswith("head.") for name in changed)
    if mode != "frozen":
        assert any(name.startswith("encoder.") for name in changed)
    assert history[["training_loss", "validation_loss", "validation_accuracy", "validation_macro_f1"]].notna().all().all()
    best = history.sort_values(["validation_macro_f1", "epoch"], ascending=[False, True]).iloc[0]
    assert int(best.epoch) == status["selected_epoch"]
    verification = dict(**preflight, frozen_parameters_unchanged=frozen_unchanged,
        frozen_parameter_tensors=len(frozen_hashes), updated_trainable_tensors=len(changed),
        selected_checkpoint_sha256=file_sha256(output / "best_checkpoint.pt"),
        complete_training_action_seconds=time.perf_counter()-started, test_evaluated=False)
    write_json(output / "parameter_verification.json", verification)
    print("TRAINING_COMPLETE", json.dumps(status), flush=True)


def lock_all_selections():
    from src.minilm_experiments import file_sha256
    records, head_hashes = {}, set()
    for protocol, mode in MATRIX:
        _, output = run_directory(protocol, mode)
        status = json.loads((output / "status.json").read_text())
        assert status["status"] == "training_completed_test_not_evaluated" and not status["test_evaluated"]
        assert file_sha256(output / "best_checkpoint.pt") == status["checkpoint_sha256"]
        verification = json.loads((output / "parameter_verification.json").read_text())
        assert verification["frozen_parameters_unchanged"]
        head_hashes.add(verification["initial_head_sha256"])
        records[f"{protocol}_{mode}"] = dict(run_directory=str(output.relative_to(ROOT)),
            selected_epoch=status["selected_epoch"], validation_macro_f1=status["validation_macro_f1"],
            checkpoint_sha256=status["checkpoint_sha256"],
            configuration_sha256=file_sha256(output / "configuration.json"),
            history_sha256=file_sha256(output / "history.csv"))
    assert len(records) == 6 and len(head_hashes) == 1
    path = SUMMARY / "selection_lock.json"
    if path.exists():
        raise FileExistsError("All-run selection lock already exists.")
    write_json(path, dict(locked_utc=utc(), selection="Validation macro-F1, earlier epoch on ties",
        all_six_completed_before_test=True, initial_head_sha256=head_hashes.pop(), runs=records))
    print("ALL_SIX_CHECKPOINTS_LOCKED", flush=True)


def test_child(protocol, mode):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, f1_score
    from src.classification import export_evaluation
    from src.minilm_classifier import load_classifier
    from src.minilm_experiments import file_sha256, load_protocol, prepare_documents, verified_guardian_embeddings
    from src.minilm_training import evaluate_documents, restore_checkpoint
    _, output = run_directory(protocol, mode)
    lock = json.loads((SUMMARY / "selection_lock.json").read_text())
    assert set(lock["runs"]) == {f"{p}_{m}" for p, m in MATRIX}
    fixed = lock["runs"][f"{protocol}_{mode}"]
    for filename, key in [("best_checkpoint.pt", "checkpoint_sha256"), ("configuration.json", "configuration_sha256"), ("history.csv", "history_sha256")]:
        assert file_sha256(output / filename) == fixed[key]
    status = json.loads((output / "status.json").read_text())
    assert status["status"] == "training_completed_test_not_evaluated" and not status["test_evaluated"]
    config = json.loads((output / "configuration.json").read_text())
    for relative, digest in config["input_sha256"].items():
        assert file_sha256(ROOT / relative) == digest
    for name, digest in config["source_sha256"].items():
        assert file_sha256(ROOT / "src" / name) == digest
    from src.transformer_embeddings import MODEL_REVISION
    assert file_sha256(ROOT / "models/transformer_embeddings" / MODEL_REVISION / "model.safetensors") == config["model_weights_sha256"]
    started = time.perf_counter()
    frames, labels, _ = load_protocol(ROOT, protocol, ("train", "test"))
    assert labels == config["labels"] and len(frames["test"]) == 109
    model = load_classifier(ROOT, mode, 42, config["chunk_batch_size"])
    restored = restore_checkpoint(model, output / "best_checkpoint.pt")
    assert restored["epoch"] == fixed["selected_epoch"]
    cache = verified_guardian_embeddings(ROOT, pd.concat(frames.values(), ignore_index=True)) if config["frozen_cache"] else None
    documents = {s: prepare_documents(f, model.tokenizer, labels, cache) for s, f in frames.items()}
    # Post-selection training diagnostics quantify the gap without any further fitting.
    tick = time.perf_counter()
    training_metrics, _ = evaluate_documents(model, documents["train"], labels)
    training_seconds = time.perf_counter()-tick
    write_json(output / "selected_training_diagnostics.json", dict(**training_metrics,
        inference_seconds=training_seconds, diagnostic_only=True, used_for_selection=False))
    tick = time.perf_counter()
    metrics, predictions = evaluate_documents(model, documents["test"], labels)
    inference_seconds = time.perf_counter()-tick
    metrics.update(weighted_f1=f1_score(predictions.author, predictions.predicted_author, average="weighted", zero_division=0),
        correct_predictions=int((predictions.author == predictions.predicted_author).sum()), test_articles=109,
        inference_seconds=inference_seconds, selected_epoch=fixed["selected_epoch"])
    evaluation = output / "test_evaluation"
    evaluation.mkdir(exist_ok=False)
    _, cm = export_evaluation(predictions, predictions.predicted_author, labels, evaluation, protocol)
    fig, ax = plt.subplots(figsize=(12, 10))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, xticks_rotation=90, colorbar=False)
    fig.tight_layout(); fig.savefig(evaluation / "confusion_matrix.png", dpi=150); plt.close(fig)
    metrics["complete_test_action_seconds"] = time.perf_counter()-started
    write_json(evaluation / "metrics.json", metrics)
    status.update(status="completed", test_evaluated=True, inference_seconds=inference_seconds,
        selected_training_diagnostic_seconds=training_seconds, test_completed_utc=utc(),
        selection_lock_sha256=file_sha256(SUMMARY / "selection_lock.json"))
    write_json(output / "status.json", status)
    print("TEST_COMPLETE", protocol, mode, json.dumps(metrics), flush=True)


def monitored_child(stage, protocol, mode):
    import psutil
    logpath = SUMMARY / "logs" / f"{protocol}_{mode}_{stage}.log"
    samples, started = [], time.perf_counter()
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--stage", stage,
               "--protocol", protocol, "--mode", mode]
    with logpath.open("x", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        watched = psutil.Process(process.pid)
        last_history = ""
        while process.poll() is None:
            try:
                memory = watched.memory_info()
                samples.append(dict(seconds=time.perf_counter()-started, rss_mib=memory.rss/2**20,
                    peak_working_set_mib=getattr(memory, "peak_wset", memory.rss)/2**20,
                    available_system_mib=psutil.virtual_memory().available/2**20))
            except psutil.NoSuchProcess:
                break
            _, output = run_directory(protocol, mode)
            history = output / "history.csv"
            if stage == "train" and history.exists():
                contents = history.read_text()
                if len(contents.splitlines()) > 1 and contents != last_history:
                    print(protocol, mode, "EPOCH", contents.splitlines()[-1], flush=True)
                    last_history = contents
            time.sleep(1)
        code = process.wait()
    import pandas as pd
    pd.DataFrame(samples).to_csv(logpath.with_suffix(".memory.csv"), index=False)
    child_memory = json.loads((SUMMARY / "logs" / f"{protocol}_{mode}_{stage}.child_memory.json").read_text()) if code == 0 else {}
    record = dict(stage=stage, protocol=protocol, mode=mode, process_exit_code=code,
        action_wall_seconds=time.perf_counter()-started,
        sampled_peak_rss_mib=max((s["rss_mib"] for s in samples), default=0),
        process_peak_working_set_mib=max(child_memory.get("peak_working_set_mib", 0), max((s["peak_working_set_mib"] for s in samples), default=0)),
        memory_sampling_seconds=1, log=str(logpath.relative_to(ROOT)))
    write_json(logpath.with_suffix(".runtime.json"), record)
    print("STAGE_COMPLETE", json.dumps(record), flush=True)
    if code:
        raise RuntimeError(f"{stage} failed for {protocol}/{mode}; preserved log: {logpath}")


def execute():
    if (SUMMARY / "execution_status.json").exists():
        raise FileExistsError("A Guardian execution already exists; do not overwrite/relaunch.")
    for protocol, mode in MATRIX:
        _, output = run_directory(protocol, mode)
        if output.exists():
            raise FileExistsError(f"Existing official run: {output}")
    SUMMARY.mkdir(parents=True, exist_ok=True)
    (SUMMARY / "logs").mkdir(exist_ok=True)
    write_json(SUMMARY / "execution_status.json", dict(status="training", started_utc=utc(),
        matrix=[dict(protocol=p, mode=m, seed=42) for p, m in MATRIX],
        usage_caveat="Existing documented Guardian dataset-usage uncertainty retained.",
        interpretation="Exploratory single-seed extensions; historical test results were already observed."))
    try:
        for protocol, mode in MATRIX:
            monitored_child("train", protocol, mode)
        lock_all_selections()
        for protocol, mode in MATRIX:
            monitored_child("test", protocol, mode)
    except Exception as error:
        state = json.loads((SUMMARY / "execution_status.json").read_text())
        state.update(status="failed", error=str(error), stopped_utc=utc())
        write_json(SUMMARY / "execution_status.json", state)
        raise
    state = json.loads((SUMMARY / "execution_status.json").read_text())
    state.update(status="completed", completed_utc=utc(), official_runs=6, reuters_neural_runs=0)
    write_json(SUMMARY / "execution_status.json", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--stage", choices=["train", "test"])
    parser.add_argument("--protocol", choices=["guardian_A", "guardian_B"])
    parser.add_argument("--mode", choices=["frozen", "partial", "full"])
    args = parser.parse_args()
    if args.stage:
        if (args.protocol, args.mode) not in MATRIX:
            parser.error("A Guardian protocol and approved mode are required.")
        (training_child if args.stage == "train" else test_child)(args.protocol, args.mode)
        import psutil
        memory = psutil.Process().memory_info()
        write_json(SUMMARY / "logs" / f"{args.protocol}_{args.mode}_{args.stage}.child_memory.json",
            dict(rss_mib=memory.rss/2**20, peak_working_set_mib=getattr(memory, "peak_wset", memory.rss)/2**20))
    elif args.execute:
        execute()
    else:
        print(json.dumps(dict(action="plan_only", matrix=MATRIX), indent=2))


if __name__ == "__main__":
    main()
