"""Reuters cache and nine-run gating; no extra official model fitting."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from src.minilm_experiments import load_protocol, file_sha256
from src.reuters_neural import verified_reuters_embeddings
ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location("reuters_runs",ROOT/"scripts/run_reuters_neural.py")
RUNS=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(RUNS)


class ReutersNeuralTests(unittest.TestCase):
    def test_exact_nine_run_matrix_and_settings(self):
        self.assertEqual(RUNS.MATRIX,[(m,s) for s in [42,43,44] for m in ["frozen","partial","full"]])
        for mode,seed in RUNS.MATRIX:
            c,p=RUNS.run_directory(mode,seed)
            self.assertEqual(c["seed"],seed);self.assertEqual(c["protocol_key"],"reuters")
            self.assertEqual(c["encoder_lr"],2e-5);self.assertEqual(c["head_lr"],.001)
            self.assertEqual((c["max_epochs"],c["patience"],c["accumulation"]),(5,2,4))
        with self.assertRaises(AssertionError):RUNS.run_directory("full",45)

    @unittest.skipUnless(all((ROOT/p).is_file() for p in ['results/reuters_baselines/minilm/cache/document_embeddings.npz','data/reuters_prepared/local/primary_document_pool.jsonl']) and (ROOT/'models/transformer_embeddings').is_dir(), "Authorized local pool/cache absent in publication view")
    def test_cache_identity_and_norm_and_reject_changed_text(self):
        frames,_,_=load_protocol(ROOT,"reuters")
        frame=frames["train"].iloc[:3].copy()
        cache=verified_reuters_embeddings(ROOT,frame)
        self.assertEqual(list(cache),frame.record_id.tolist())
        for vector in cache.values():
            self.assertEqual(vector.shape,(384,));self.assertAlmostEqual(float(np.linalg.norm(vector)),1,places=5)
        frame.loc[0,"clean_sha256"]="changed"
        with self.assertRaises(ValueError):verified_reuters_embeddings(ROOT,frame)

    def test_nine_lock_requires_complete_runs_and_matched_heads_per_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);summary=root/"summary";summary.mkdir();mapping={}
            for mode,seed in RUNS.MATRIX:
                p=root/RUNS.key(mode,seed);p.mkdir();mapping[(mode,seed)]=({},p)
                for name in ["best_checkpoint.pt","configuration.json","history.csv"]:(p/name).write_bytes(b"fixture")
                RUNS.write_json(p/"status.json",dict(status="training_completed_test_not_evaluated",test_evaluated=False,
                    checkpoint_sha256=file_sha256(p/"best_checkpoint.pt"),selected_epoch=1,validation_macro_f1=.1))
                RUNS.write_json(p/"parameter_verification.json",dict(frozen_parameters_unchanged=True,initial_head_sha256=str(seed)))
            final=mapping[RUNS.MATRIX[-1]][1]
            original=json.loads((final/"status.json").read_text());RUNS.write_json(final/"status.json",dict(original,status="incomplete"))
            with patch.object(RUNS,"ROOT",root),patch.object(RUNS,"SUMMARY",summary),patch.object(RUNS,"run_directory",side_effect=lambda m,s:mapping[(m,s)]):
                with self.assertRaises(AssertionError):RUNS.lock_all_selections()
                RUNS.write_json(final/"status.json",original)
                RUNS.write_json(final/"parameter_verification.json",dict(frozen_parameters_unchanged=True,initial_head_sha256="wrong"))
                with self.assertRaises(AssertionError):RUNS.lock_all_selections()
                RUNS.write_json(final/"parameter_verification.json",dict(frozen_parameters_unchanged=True,initial_head_sha256="44"))
                RUNS.lock_all_selections()
                lock=json.loads((summary/"selection_lock.json").read_text())
                self.assertEqual(len(lock["runs"]),9);self.assertTrue(lock["all_nine_completed_before_test"])
                with self.assertRaises(FileExistsError):RUNS.lock_all_selections()


if __name__=="__main__":unittest.main()
