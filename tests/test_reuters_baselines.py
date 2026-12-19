"""Focused tests for the new Reuters orchestration, not additional official fits."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.classification import classification_metrics, export_evaluation
from src.reuters_baselines import (evaluate_baseline, freeze_selections, select_baseline,
                                  verify_saved_evaluation, write_json)

ROOT = Path(__file__).resolve().parents[1]


class ReutersBaselineTests(unittest.TestCase):
    def test_all_selections_required_and_lock_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with self.assertRaises(ValueError):
                freeze_selections(output, {"tfidf": (None, {"selected_C": 1})})
            selected = {m: (None, {"selected_C": 1}) for m in ["tfidf", "stylometry", "minilm"]}
            freeze_selections(output, selected)
            first = (output / "selection_lock.json").read_bytes()
            with self.assertRaises(FileExistsError):
                freeze_selections(output, selected)
            self.assertEqual(first, (output / "selection_lock.json").read_bytes())

    def test_tfidf_selection_never_reads_test_objects(self):
        labels = [f"author_{i:02}" for i in range(13)]
        frames = {"train": pd.DataFrame({"author": labels * 2}),
                  "validation": pd.DataFrame({"author": labels}), "test": object()}
        matrices = {"train": np.vstack([np.eye(13), np.eye(13)]),
                    "validation": np.eye(13), "test": object()}
        config = dict(C_candidates=[.1, 1., 10.],
            logistic_regression=dict(solver="lbfgs", max_iter=2000, random_state=42, tol=1e-4),
            selection={"tfidf_and_stylometry": "macro-F1, accuracy, smaller C"})
        with tempfile.TemporaryDirectory() as directory:
            winner, choice = select_baseline("tfidf", matrices, frames, labels, config, Path(directory))
            # Every candidate is perfect on this synthetic fixture; smaller C wins.
            self.assertEqual(choice["selected_C"], .1)
            self.assertFalse(choice["test_used"])
            self.assertEqual(len(pd.read_csv(Path(directory) / "validation.csv")), 3)

    def test_plot_recovery_preserves_saved_predictions_without_predicting_again(self):
        from src.minilm_experiments import file_sha256
        labels = [f"author_{i:02}" for i in range(13)]
        rows = pd.DataFrame(dict(record_id=[f"id_{i}" for i in range(13)], author=labels))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "tfidf"
            output.mkdir()
            (output / "classifier.joblib").write_bytes(b"synthetic-model-identity")
            selection = dict(fitted_model_sha256=file_sha256(output / "classifier.joblib"))
            freeze_selections(root, {m: (None, selection) for m in ["tfidf", "stylometry", "minilm"]})
            export_evaluation(rows, labels, labels, output, "reuters")
            original = (output / "test_predictions_reuters.csv").read_bytes()
            classifier = Mock()
            measured = evaluate_baseline("tfidf", classifier, None, rows, labels, output, root)
            classifier.predict.assert_not_called()
            self.assertTrue(measured["resumed_from_saved_predictions"])
            self.assertEqual(measured["accuracy"], 1.)
            self.assertEqual(original, (output / "test_predictions_reuters.csv").read_bytes())
            self.assertTrue((output / "confusion_matrix.png").is_file())
            with self.assertRaises(FileExistsError):
                evaluate_baseline("tfidf", classifier, None, rows, labels, output, root)

    def test_export_verification_detects_corrupted_metrics(self):
        labels = [f"author_{i:02}" for i in range(13)]
        rows = pd.DataFrame(dict(record_id=[f"id_{i}" for i in range(13)], author=labels))
        prediction = labels[1:] + labels[:1]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            export_evaluation(rows, prediction, labels, output, "reuters")
            metrics = dict(**classification_metrics(rows.author, prediction, labels),
                weighted_f1=f1_score(rows.author, prediction, average="weighted"),
                correct_predictions=0, test_articles=13)
            write_json(output / "metrics.json", metrics)
            self.assertTrue(verify_saved_evaluation(output, labels, rows)["metrics_match"])
            metrics["accuracy"] = .1
            write_json(output / "metrics.json", metrics)
            with self.assertRaises(AssertionError):
                verify_saved_evaluation(output, labels, rows)


if __name__ == "__main__":
    unittest.main()
