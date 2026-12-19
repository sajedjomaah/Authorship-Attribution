"""Synthetic encoder tests and read-only replay of existing embedding classifiers."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(torch is None, "Install the recorded Transformer dependencies for synthetic pooling checks.")
class EmbeddingUnitTests(unittest.TestCase):
    def setUp(self):
        from src import transformer_embeddings
        self.extraction = transformer_embeddings
        # A tiny deterministic tokenizer/model exercises masks without downloading any encoder.
        class Tokenizer:
            def __call__(self, text, **kwargs):
                return {"input_ids": list(range(3, 3 + len(text.split())))}

            def prepare_for_model(self, ids, **kwargs):
                result = {"input_ids": [1, *ids, 2], "attention_mask": [1] * (len(ids) + 2)}
                if kwargs.get("return_token_type_ids"):
                    result["token_type_ids"] = [0] * len(result["input_ids"])
                return result

            def pad(self, rows, **kwargs):
                length = max(len(row["input_ids"]) for row in rows)
                return {key: torch.tensor([row[key] + [0] * (length - len(row[key])) for row in rows])
                        for key in rows[0]}

        class Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

            def forward(self, input_ids, attention_mask, token_type_ids=None):
                hidden = torch.stack([input_ids.float(), torch.ones_like(input_ids).float()], dim=-1)
                return SimpleNamespace(last_hidden_state=hidden)

        self.tokenizer, self.encoder = Tokenizer(), Encoder()

    def test_boundaries_empty_and_weighted_normalization(self):
        split = self.extraction.split_token_ids
        for limit in [1, 3, 254, 382]:
            for count in [1, limit, limit + 1, 2 * limit, 2 * limit + 3]:
                original = list(range(count))
                chunks = split(original, limit)
                self.assertEqual([token for chunk in chunks for token in chunk], original)
                self.assertTrue(all(0 < len(chunk) <= limit for chunk in chunks))
        for ids, limit in [([], 3), ([1], 0)]:
            with self.assertRaises(ValueError):
                split(ids, limit)
        np.testing.assert_allclose(self.extraction.weighted_document_embedding([[1., 0.], [0., 1.]], [3, 1]),
                                   np.array([3., 1.]) / np.sqrt(10), atol=1e-7)
        for vectors, weights in [([[1., 0.]], [0]), ([[0., 0.]], [1]), ([[np.nan, 0.]], [1])]:
            with self.assertRaises(ValueError):
                self.extraction.weighted_document_embedding(vectors, weights)

    def test_attention_mask_special_tokens_and_document_weights(self):
        vector, info = self.extraction.encode_document("one two three four five", self.tokenizer,
                                                       self.encoder, 3, 5, batch_size=2)
        # Chunks [3,4,5] and [6,7], each with special tokens 1 and 2.
        means = np.array([[3., 1.], [4., 1.]])
        means /= np.linalg.norm(means, axis=1, keepdims=True)
        expected = np.average(means, axis=0, weights=[3, 2])
        expected /= np.linalg.norm(expected)
        np.testing.assert_allclose(vector, expected, atol=1e-7)
        self.assertAlmostEqual(float(np.linalg.norm(vector)), 1., places=6)
        self.assertEqual(info, dict(token_count=5, chunk_count=2, min_chunk_tokens=2, max_chunk_tokens=3))
        self.assertFalse(self.encoder.training)
        self.assertTrue(all(p.grad is None for p in self.encoder.parameters()))
        for text in ["", "   ", None]:
            with self.assertRaises(ValueError):
                self.extraction.encode_document(text, self.tokenizer, self.encoder, 3, 5)
        with self.assertRaises(ValueError):
            self.extraction.encode_document("one two three", self.tokenizer, self.encoder, 3, 4)
        self.encoder.requires_grad_(True)
        with self.assertRaises(ValueError):
            self.extraction.encode_document("one", self.tokenizer, self.encoder, 3, 5)

    def test_frozen_loader_preserves_download_and_model_flags(self):
        import sys
        from unittest.mock import Mock
        from src.encoder_workflow import MODEL_FILES, load_frozen_encoder
        tokenizer = Mock()
        encoder = self.encoder
        auto_tokenizer = SimpleNamespace(from_pretrained=Mock(return_value=tokenizer))
        auto_model = SimpleNamespace(from_pretrained=Mock(return_value=encoder))
        download = Mock()
        modules = {"huggingface_hub": SimpleNamespace(snapshot_download=download),
                   "transformers": SimpleNamespace(AutoModel=auto_model, AutoTokenizer=auto_tokenizer)}
        with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules, modules):
            directory = Path(temporary) / "model"
            actual_tokenizer, actual_encoder = load_frozen_encoder("pinned-model", "revision", directory, "cpu")
            download.assert_called_once_with("pinned-model", revision="revision", local_dir=str(directory),
                cache_dir=str(directory.parent / ".hub"), allow_patterns=MODEL_FILES)
            self.assertIs(actual_tokenizer, tokenizer)
            self.assertIs(actual_encoder, encoder)
            self.assertFalse(encoder.training)
            self.assertTrue(all(not p.requires_grad for p in encoder.parameters()))
            auto_model.from_pretrained.assert_called_with(directory, local_files_only=True,
                                                         trust_remote_code=False, use_safetensors=True)
            for name in MODEL_FILES:
                path = directory / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            download.reset_mock()
            load_frozen_encoder("pinned-model", "revision", directory, "cpu")
            download.assert_not_called()

    def test_mpnet_adapter_and_shared_orchestration(self):
        from src.mpnet_embeddings import MPNetTokenizerAdapter, encode_document
        from src.encoder_workflow import collect_document_embeddings
        adapter = MPNetTokenizerAdapter(self.tokenizer)
        self.assertNotIn("token_type_ids", adapter.prepare_for_model([3], return_token_type_ids=True))
        pool = pd.DataFrame({"record_id": ["b", "a"], "text": ["one two", "three"],
                             "clean_sha256": ["hash-b", "hash-a"]})
        calls = []
        def cached(record_id, text, digest, config, cache, tokenizer, encoder, batch_size):
            calls.append((record_id, digest, batch_size))
            return np.array([1., 0.]), {"token_count": len(text.split())}
        vectors, diagnostics = collect_document_embeddings(pool, {}, None, self.tokenizer,
                                                           self.encoder, cached, 4)
        self.assertEqual(calls, [("b", "hash-b", 4), ("a", "hash-a", 4)])
        self.assertEqual(diagnostics.record_id.tolist(), ["b", "a"])
        self.assertEqual(vectors.shape, (2, 2))
        expected, _ = self.extraction.encode_document("one two", self.tokenizer, self.encoder, 3, 5)
        actual, _ = encode_document("one two", self.tokenizer, self.encoder, 3, 5)
        np.testing.assert_array_equal(expected, actual)

    def test_cache_hits_invalidation_and_corruption_checks(self):
        config = dict(embedding_dimension=2, content_token_limit=3, max_sequence_length=5, revision="synthetic")
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            def get(text="one two", settings=config, record_id="article"):
                digest = hashlib.sha256(text.encode()).hexdigest()
                return self.extraction.cached_document_embedding(record_id, text, digest, settings,
                    cache, self.tokenizer, self.encoder)
            with patch.object(self.extraction, "encode_document", wraps=self.extraction.encode_document) as encode:
                first, info = get()
                second, hit = get()
                np.testing.assert_array_equal(first, second)
                self.assertTrue(hit["cache_hit"])
                self.assertEqual(encode.call_count, 1)
                get("one two three")
                get(settings={**config, "revision": "different"})
                get(record_id="another-article")
                self.assertEqual(encode.call_count, 4)
            with self.assertRaises(ValueError):
                self.extraction.cached_document_embedding("article", "changed", "bad-hash", config,
                                                         cache, self.tokenizer, self.encoder)
            path = cache / (info["cache_key"] + ".npz")
            with np.load(path, allow_pickle=False) as saved:
                identity = saved["identity"].copy()
                diagnostics = saved["diagnostics"].copy()
            for vector, ident in [(np.array([1.]), identity), (np.array([0., 0.]), identity),
                                  (np.array([1., 0.]), np.array("wrong identity"))]:
                np.savez_compressed(path, embedding=vector, identity=ident, diagnostics=diagnostics)
                with self.assertRaises(ValueError):
                    get()
            self.assertFalse(list(cache.glob("*.tmp.npz")))


class SavedEmbeddingTests(unittest.TestCase):
    def test_saved_cache_scalers_and_prediction_reconstruction(self):
        for method in ["transformer_embeddings", "mpnet_embeddings"]:
            directory = ROOT / "results" / method
            cache = directory / "cache/document_embeddings.npz"
            with self.subTest(method=method):
                if not cache.exists():
                    self.skipTest("Local embedding caches are not available; no inference is performed.")
                status = json.loads((directory / "run_status.json").read_text())
                config = json.loads((directory / "model_configuration.json").read_text())
                with np.load(cache, allow_pickle=False) as saved:
                    vectors, ids = saved["embeddings"], saved["record_ids"]
                    self.assertEqual(json.loads(str(saved["configuration"].item())), config)
                self.assertEqual(hashlib.sha256(vectors.tobytes()).hexdigest(), status["embedding_matrix_sha256"])
                np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
                features = pd.DataFrame(vectors, index=ids)
                for row in pd.read_csv(directory / "chunk_diagnostics.csv").itertuples():
                    with np.load(directory / "cache" / (row.cache_key + ".npz"), allow_pickle=False) as saved:
                        identity = json.loads(str(saved["identity"].item()))
                        self.assertEqual(identity, dict(record_id=row.record_id, clean_sha256=row.clean_sha256, config=config))
                        np.testing.assert_array_equal(saved["embedding"], features.loc[row.record_id])
                for experiment in "AB":
                    manifest = pd.read_csv(ROOT / f"data/guardian_prepared/manifests/experiment_{experiment}.csv")
                    with np.load(directory / f"classifier_parameters_{experiment}.npz", allow_pickle=False) as parameters:
                        train = features.loc[manifest.loc[manifest.split.eq("train"), "record_id"]].to_numpy(dtype=np.float64)
                        np.testing.assert_allclose(train.mean(axis=0), parameters["scaler_mean"], atol=1e-12)
                        np.testing.assert_allclose(train.var(axis=0), parameters["scaler_variance"], atol=1e-12)
                        for split in ["validation", "test"]:
                            values = features.loc[manifest.loc[manifest.split.eq(split), "record_id"]].to_numpy().copy()
                            values -= parameters["scaler_mean"]
                            values /= parameters["scaler_scale"]
                            logits = values @ parameters["coefficients"].T + parameters["intercept"]
                            predictions = parameters["classes"][logits.argmax(axis=1)]
                            saved = pd.read_csv(directory / f"{split}_predictions_{experiment}.csv")
                            np.testing.assert_array_equal(predictions, saved.predicted_author)


if __name__ == "__main__":
    unittest.main()
