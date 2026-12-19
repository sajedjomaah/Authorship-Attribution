"""Coordinator safety checks; no additional neural fitting or official scoring."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("guardian_runs", ROOT / "scripts/run_guardian_neural.py")
RUNS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNS)


class GuardianCoordinatorTests(unittest.TestCase):
    def test_exact_six_run_matrix_and_fixed_settings(self):
        self.assertEqual(RUNS.MATRIX, [(p, m) for p in ["guardian_A", "guardian_B"]
                         for m in ["frozen", "partial", "full"]])
        for protocol, mode in RUNS.MATRIX:
            config, output = RUNS.run_directory(protocol, mode)
            self.assertEqual(config["seed"], 42)
            self.assertEqual(config["max_epochs"], 5)
            self.assertEqual(config["accumulation"], 4)
            self.assertEqual(config["patience"], 2)
            self.assertEqual(config["encoder_lr"], 2e-5)
            self.assertEqual(config["head_lr"], .001)
            self.assertEqual(config["device"], "cpu")
            self.assertEqual(config["dtype"], "float32")
        with self.assertRaises(AssertionError):
            RUNS.run_directory("reuters", "full")

    def test_all_six_completed_and_heads_matched_before_test_lock(self):
        from src.minilm_experiments import file_sha256
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = root / "summary"
            summary.mkdir()
            mapping = {}
            for protocol, mode in RUNS.MATRIX:
                output = root / f"{protocol}_{mode}"
                output.mkdir()
                mapping[(protocol, mode)] = ({}, output)
                for name in ["best_checkpoint.pt", "configuration.json", "history.csv"]:
                    (output / name).write_bytes(b"synthetic-fixture")
                RUNS.write_json(output / "status.json", dict(status="training_completed_test_not_evaluated",
                    test_evaluated=False, checkpoint_sha256=file_sha256(output / "best_checkpoint.pt"),
                    selected_epoch=1, validation_macro_f1=.1))
                RUNS.write_json(output / "parameter_verification.json", dict(frozen_parameters_unchanged=True,
                    initial_head_sha256="matched"))
            final = mapping[RUNS.MATRIX[-1]][1]
            status = json.loads((final / "status.json").read_text())
            incomplete = dict(status, status="incomplete")
            RUNS.write_json(final / "status.json", incomplete)
            with patch.object(RUNS, "ROOT", root), patch.object(RUNS, "SUMMARY", summary), patch.object(RUNS, "run_directory", side_effect=lambda p,m: mapping[(p,m)]):
                with self.assertRaises(AssertionError):
                    RUNS.lock_all_selections()
                RUNS.write_json(final / "status.json", status)
                RUNS.write_json(final / "parameter_verification.json", dict(frozen_parameters_unchanged=True,
                    initial_head_sha256="different"))
                with self.assertRaises(AssertionError):
                    RUNS.lock_all_selections()
                RUNS.write_json(final / "parameter_verification.json", dict(frozen_parameters_unchanged=True,
                    initial_head_sha256="matched"))
                RUNS.lock_all_selections()
                lock = json.loads((summary / "selection_lock.json").read_text())
                self.assertTrue(lock["all_six_completed_before_test"])
                self.assertEqual(len(lock["runs"]), 6)
                with self.assertRaises(FileExistsError):
                    RUNS.lock_all_selections()


if __name__ == "__main__":
    unittest.main()
