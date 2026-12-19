"""A plain document-level training loop, validation selection and checkpoint helpers."""
import hashlib
import json
from pathlib import Path
import random
import time

import pandas as pd
import torch
from torch.nn import functional as F

from src.classification import classification_metrics
from src.minilm_classifier import make_optimizer, parameter_counts
from src.transformer_embeddings import MODEL_NAME, MODEL_REVISION


def train_epoch(model, documents, optimizer, accumulation=4, seed=42):
    """Each article contributes equally, including the final incomplete group."""
    if not documents or accumulation < 1:
        raise ValueError("Need training documents and positive accumulation.")
    model.train()
    order = list(range(len(documents)))
    random.Random(seed).shuffle(order)
    total_loss, steps = 0., 0
    for start in range(0, len(order), accumulation):
        group = order[start:start + accumulation]
        optimizer.zero_grad(set_to_none=True)
        for index in group:
            row = documents[index]
            logits = model(row["document"])
            loss = F.cross_entropy(logits, torch.tensor([row["label"]]))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite document training loss.")
            total_loss += float(loss.detach())
            (loss / len(group)).backward()
        optimizer.step()
        steps += 1
    return dict(loss=total_loss / len(documents), optimizer_steps=steps)


@torch.no_grad()
def evaluate_documents(model, documents, labels):
    """One loss and one prediction per document; no fitting or checkpoint decisions."""
    if not documents:
        raise ValueError("No evaluation documents.")
    model.eval()
    rows, loss_sum = [], 0.
    for row in documents:
        logits = model(row["document"])
        loss = F.cross_entropy(logits, torch.tensor([row["label"]]))
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite evaluation loss.")
        loss_sum += float(loss)
        rows.append(dict(record_id=row["record_id"], author=row["author"],
                         predicted_author=labels[int(logits.argmax(1))]))
    predictions = pd.DataFrame(rows)
    metrics = {"loss": loss_sum / len(documents),
               **classification_metrics(predictions.author, predictions.predicted_author, labels)}
    return metrics, predictions


def save_checkpoint(model, path, epoch, validation_macro_f1):
    temporary = path.with_suffix(".tmp")
    torch.save(dict(state_dict=model.state_dict(), epoch=epoch,
                    validation_macro_f1=validation_macro_f1), temporary)
    temporary.replace(path)


def restore_checkpoint(model, path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()
    return dict(epoch=saved["epoch"], validation_macro_f1=saved["validation_macro_f1"])


def fit(model, training, validation, labels, config, output_directory):
    """Training and validation only. Test documents are not a parameter of this function."""
    if not training or not validation or len(labels) != 13:
        raise ValueError("Need training/validation documents and 13 author labels.")
    if any(row["split"] != "train" for row in training) or any(row["split"] != "validation" for row in validation):
        raise ValueError("fit accepts only training and validation assignments.")
    if {r["record_id"] for r in training} & {r["record_id"] for r in validation}:
        raise ValueError("Training/validation document IDs overlap.")
    if config["max_epochs"] < 1 or config["patience"] < 1 or config["accumulation"] < 1:
        raise ValueError("Epochs, patience and accumulation must be positive.")
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)  # Never overwrite even an interrupted run.
    configuration = {**config, "labels": labels, "model_name": MODEL_NAME, "revision": MODEL_REVISION,
                     "parameter_counts": parameter_counts(model), "backbone_pooler": "unused component omitted"}
    (output / "configuration.json").write_text(json.dumps(configuration, indent=2) + "\n", encoding="utf-8")
    optimizer = make_optimizer(model, config["encoder_lr"], config["head_lr"], config["weight_decay"])
    checkpoint = output / "best_checkpoint.pt"
    history, best_score, best_epoch, stale = [], -float("inf"), 0, 0
    began = time.perf_counter()
    for epoch in range(1, config["max_epochs"] + 1):
        tick = time.perf_counter()
        train = train_epoch(model, training, optimizer, config["accumulation"], config["seed"] + epoch)
        training_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        measured, predictions = evaluate_documents(model, validation, labels)
        history.append(dict(epoch=epoch, training_loss=train["loss"], validation_loss=measured["loss"],
            validation_accuracy=measured["accuracy"], validation_macro_f1=measured["macro_f1"],
            optimizer_steps=train["optimizer_steps"], training_seconds=training_seconds,
            validation_seconds=time.perf_counter() - tick))
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        if measured["macro_f1"] > best_score:  # Strict comparison preserves the earlier epoch on ties.
            best_score, best_epoch, stale = measured["macro_f1"], epoch, 0
            save_checkpoint(model, checkpoint, epoch, best_score)
            predictions.to_csv(output / "best_validation_predictions.csv", index=False)
            (output / "best_validation_metrics.json").write_text(json.dumps(measured, indent=2) + "\n")
        else:
            stale += 1
        if stale >= config["patience"]:
            break
    restored = restore_checkpoint(model, checkpoint)
    assert restored["epoch"] == best_epoch
    status = dict(status="training_completed_test_not_evaluated", selected_epoch=best_epoch,
        validation_macro_f1=best_score, epochs_completed=len(history), runtime_seconds=time.perf_counter() - began,
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(), test_evaluated=False,
        run_kind=config.get("run_kind", "official"))
    (output / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    return status, pd.DataFrame(history)
