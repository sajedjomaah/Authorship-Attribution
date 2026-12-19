"""Bounded Phase 2C checks; only original-training articles, temporary checkpoints."""
import gc
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.minilm_classifier import load_classifier, parameter_counts, tokenize_document
from src.minilm_experiments import load_protocol, prepare_documents, verified_guardian_embeddings
from src.minilm_training import fit, restore_checkpoint


def run():
    destination = ROOT / "audits/minilm_phase2c"
    destination.mkdir(parents=True, exist_ok=True)
    plan = json.loads((ROOT / "configs/minilm_finetuning.json").read_text())
    guardian, guardian_labels, _ = load_protocol(ROOT, "guardian_A", ("train",))
    guardian_b, _, _ = load_protocol(ROOT, "guardian_B", ("train",))
    allowed = set(guardian_b["train"].record_id)
    guardian_frame = guardian["train"].loc[guardian["train"].record_id.isin(allowed)].copy()
    reuters, reuters_labels, _ = load_protocol(ROOT, "reuters", ("train",))
    selection_model = load_classifier(ROOT, "frozen")
    frames, descriptions = {}, []
    for dataset, frame, labels in [("guardian", guardian_frame, guardian_labels), ("reuters", reuters["train"], reuters_labels)]:
        lengths = frame.text.map(lambda text: tokenize_document(text, selection_model.tokenizer)["token_count"])
        ordered = frame.assign(token_count=lengths).sort_values(["token_count", "record_id"], kind="stable")
        # Median and 90th-percentile examples train; 25th-percentile example is a temporary holdout.
        selected = ordered.iloc[[int((len(ordered)-1)*q) for q in [.5, .9, .25]]].copy().reset_index(drop=True)
        selected["source_split"] = "train"
        selected["split"] = ["train", "train", "validation"]
        frames[dataset] = (selected, labels)
        for row in selected.itertuples():
            descriptions.append(dict(dataset=dataset, record_id=row.record_id, source_split="train",
                verification_role=row.split, token_count=row.token_count, chunks=(row.token_count+253)//254))
    del selection_model
    gc.collect()
    pd.DataFrame(descriptions).to_csv(destination / "smoke_selection.csv", index=False)
    results = []
    process = psutil.Process()
    for dataset, (frame, labels) in frames.items():
        for mode in plan["modes"]:
            start = time.perf_counter()
            value = load_classifier(ROOT, mode)
            counts = parameter_counts(value)
            rows = prepare_documents(frame, value.tokenizer, labels)
            frozen_snapshots = {name: p.detach().clone() for name, p in value.named_parameters() if not p.requires_grad}
            trainable_before = {name: p.detach().clone() for name, p in value.named_parameters() if p.requires_grad}
            equivalence_error = None
            value.eval()
            with torch.no_grad():
                logits = value(rows[0]["document"])
                assert logits.shape == (1, 13) and torch.isfinite(logits).all()
                if dataset == "guardian" and mode == "frozen":
                    old = verified_guardian_embeddings(ROOT, frame)
                    fresh = value.document_embedding(rows[0]["document"]).numpy()
                    equivalence_error = float(np.max(np.abs(fresh-old[frame.iloc[0].record_id])))
                    np.testing.assert_allclose(fresh, old[frame.iloc[0].record_id], atol=1e-6, rtol=1e-5)
                    cached_logits = value({"embedding": old[frame.iloc[0].record_id]})
                    torch.testing.assert_close(logits, cached_logits, atol=1e-6, rtol=1e-5)
            config = {**plan["defaults"], "max_epochs": 1, "seed": 42, "mode": mode,
                      "run_kind": "bounded_verification_original_training_only"}
            with tempfile.TemporaryDirectory(prefix="minilm_phase2c_") as temporary:
                output = Path(temporary) / "verification"
                status, history = fit(value, rows[:2], rows[2:], labels, config, output)
                assert status["epochs_completed"] == 1 and not status["test_evaluated"]
                assert history.iloc[0].optimizer_steps == 1
                for name, original in frozen_snapshots.items():
                    assert torch.equal(dict(value.named_parameters())[name], original), name
                changed = [name for name, original in trainable_before.items()
                           if not torch.equal(dict(value.named_parameters())[name], original)]
                assert any(name.startswith("head.") for name in changed)
                if mode != "frozen":
                    assert any(name.startswith("encoder.") for name in changed)
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in value.parameters() if p.requires_grad)
                with torch.no_grad():
                    expected = value(rows[0]["document"]).clone()
                    value.head.bias.add_(1)
                restore_checkpoint(value, output / "best_checkpoint.pt")
                with torch.no_grad():
                    torch.testing.assert_close(value(rows[0]["document"]), expected, atol=0, rtol=0)
                memory = process.memory_info()
                results.append(dict(dataset=dataset, mode=mode, **counts,
                    elapsed_seconds=time.perf_counter()-start,
                    training_seconds=float(history.iloc[0].training_seconds),
                    training_seconds_per_document=float(history.iloc[0].training_seconds)/2,
                    validation_seconds_per_document=float(history.iloc[0].validation_seconds),
                    training_loss=float(history.iloc[0].training_loss), validation_loss=float(history.iloc[0].validation_loss),
                    rss_mib=memory.rss/2**20, process_peak_mib=getattr(memory, "peak_wset", memory.rss)/2**20,
                    frozen_cache_max_absolute_error=equivalence_error,
                    frozen_parameters_unchanged=True, trainable_gradients_finite=True,
                    checkpoint_restoration_exact=True, temporary_checkpoint_deleted_on_exit=True,
                    official_test_used=False))
            print(json.dumps(results[-1]), flush=True)
            del value, rows, frozen_snapshots, trainable_before
            gc.collect()
    table = pd.DataFrame(results)
    table.to_csv(destination / "smoke_results.csv", index=False)
    estimates = []
    for dataset, training_count, validation_count, test_count, runs_per_mode in [("guardian", 97, 78, 109, 2), ("reuters", 503, 130, 636, 3)]:
        for mode in plan["modes"]:
            row = table.loc[(table.dataset == dataset) & (table["mode"] == mode)].iloc[0]
            five_epoch_seconds = 5*(training_count*row.training_seconds_per_document + validation_count*row.validation_seconds_per_document)
            estimates.append(dict(dataset=dataset, mode=mode, runs=runs_per_mode,
                five_epoch_seconds_per_run=five_epoch_seconds,
                final_test_seconds_per_run=test_count*row.validation_seconds_per_document,
                total_seconds=(five_epoch_seconds+test_count*row.validation_seconds_per_document)*runs_per_mode))
    pd.DataFrame(estimates).to_csv(destination / "runtime_estimates.csv", index=False)
    metadata = dict(scope="Verification only; no official experiment launched",
        official_test_articles_used=False, guardian_candidate_count=len(guardian_frame),
        selection="Median and p90 train; p25 temporary holdout, all drawn from original train; Guardian intersection of A/B train IDs",
        memory_note="RSS includes verification snapshots; peak working set is cumulative for this process, not an isolated mode benchmark",
        estimate_note="Linear extrapolation of two representative training articles and one temporary holdout, five epochs plus one final test inference estimate; no test articles processed for timing, no early stopping or frozen cache savings; add 30-100% for length variability, throttling and checkpoint IO",
        estimated_15_run_hours=sum(r["total_seconds"] for r in estimates)/3600,
        checkpoints="All verification checkpoints deleted with TemporaryDirectory; no official outputs")
    (destination / "verification.json").write_text(json.dumps(metadata, indent=2)+"\n")


if __name__ == "__main__":
    run()
