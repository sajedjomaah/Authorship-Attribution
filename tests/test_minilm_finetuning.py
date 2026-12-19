"""Document-level behavior with a small synthetic six-block encoder."""
import copy
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.minilm_classifier import (MiniLMDocumentClassifier, aggregate_chunks,
    make_optimizer, pool_hidden_states, tokenize_document)
from src.minilm_experiments import experiment_configuration, load_protocol, prepare_documents
from src.minilm_training import (fit, restore_checkpoint, save_checkpoint, train_epoch)

ROOT = Path(__file__).resolve().parents[1]
LABELS = [f"author_{i:02}" for i in range(13)]


class TinyTokenizer:
    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(self, text, **kwargs):
        return {"input_ids": [3 + i % 20 for i, _ in enumerate(text.split())]}

    def prepare_for_model(self, ids, **kwargs):
        ids = [1] + ids + [2]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def pad(self, chunks, **kwargs):
        maximum = max(len(c["input_ids"]) for c in chunks)
        return {key: torch.tensor([c[key] + [0] * (maximum - len(c[key])) for c in chunks])
                for key in ["input_ids", "attention_mask"]}


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=384)
        self.embeddings = nn.Embedding(24, 4)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([nn.Linear(4, 4) for _ in range(6)])

    def forward(self, input_ids, attention_mask):
        values = self.embeddings(input_ids)
        for layer in self.encoder.layer:
            values = torch.tanh(layer(values))
        return SimpleNamespace(last_hidden_state=values.repeat(1, 1, 96))


def model(mode="full", seed=42):
    torch.manual_seed(0)
    return MiniLMDocumentClassifier(TinyEncoder(), TinyTokenizer(), mode, seed, 1)


def documents(count=5, split="train"):
    tokenized = tokenize_document("one two three", TinyTokenizer())
    return [dict(record_id=f"{split}_{i}", author=LABELS[i % 13], label=i % 13,
                 split=split, document=tokenized) for i in range(count)]


class MiniLMTests(unittest.TestCase):
    def test_token_coverage_and_limit(self):
        tokenizer = TinyTokenizer()
        for size in [1, 254, 255, 508, 1001]:
            value = tokenize_document(" ".join(["word"] * size), tokenizer)
            flattened = [i for c in value["chunks"] for i in c["input_ids"][1:-1]]
            self.assertEqual(flattened, tokenizer(" ".join(["word"] * size))["input_ids"])
            self.assertEqual(sum(value["token_counts"]), size)
            self.assertTrue(all(len(c["input_ids"]) <= 256 for c in value["chunks"]))
        with self.assertRaises(ValueError):
            tokenize_document(" ", tokenizer)

    def test_padding_exclusion(self):
        hidden = torch.tensor([[[1., 0.], [0., 1.], [999., 999.]]])
        actual = pool_hidden_states(hidden, torch.tensor([[1, 1, 0]]))
        torch.testing.assert_close(actual, F.normalize(torch.tensor([[.5, .5]]), dim=1))

    def test_weighted_document_and_multichunk_gradients(self):
        chunks = torch.tensor([[1., 0.], [0., 1.], [.6, .8]], requires_grad=True)
        result = aggregate_chunks(chunks, [254, 254, 2])
        expected = F.normalize((chunks * torch.tensor([[254], [254], [2]])).sum(0) / 510, dim=0)
        torch.testing.assert_close(result, expected)
        result[0].backward()
        self.assertTrue((chunks.grad.abs().sum(1) > 0).all())
        with self.assertRaises(ValueError):
            aggregate_chunks(chunks, [0, 1, 2])

    def test_one_prediction_one_scalar_loss(self):
        value = model()
        article = tokenize_document(" ".join(["word"] * 600), TinyTokenizer())
        output = value(article)
        self.assertEqual(tuple(output.shape), (1, 13))
        loss = F.cross_entropy(output, torch.tensor([3]))
        self.assertEqual(loss.ndim, 0)
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in value.encoder.parameters()))

    def test_freezing_gradients_updates_and_modes(self):
        for mode in ["frozen", "partial", "full"]:
            value = model(mode)
            original = {n: p.detach().clone() for n, p in value.named_parameters()}
            optimizer = make_optimizer(value)
            train_epoch(value, documents(1), optimizer)
            for name, parameter in value.named_parameters():
                expected = name.startswith("head") or mode == "full" or (mode == "partial" and name.startswith(("encoder.encoder.layer.4.", "encoder.encoder.layer.5.")))
                self.assertEqual(parameter.requires_grad, expected, name)
                if expected:
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertFalse(torch.equal(parameter, original[name]), name)
                else:
                    self.assertIsNone(parameter.grad, name)
                    self.assertTrue(torch.equal(parameter, original[name]), name)
            self.assertEqual(value.encoder.embeddings.training, mode == "full")
            self.assertEqual(value.encoder.encoder.layer[0].training, mode == "full")
            self.assertEqual(value.encoder.encoder.layer[5].training, mode != "frozen")
            value.eval()
            self.assertTrue(all(not m.training for m in value.modules()))

    def test_optimizer_groups(self):
        for mode in ["frozen", "partial", "full"]:
            value = model(mode)
            optimizer = make_optimizer(value)
            self.assertEqual(optimizer.param_groups[0]["lr"], .001)
            if mode != "frozen":
                self.assertEqual(optimizer.param_groups[1]["lr"], .00002)
            actual = [id(p) for g in optimizer.param_groups for p in g["params"]]
            self.assertEqual(set(actual), {id(p) for p in value.parameters() if p.requires_grad})
            self.assertEqual(len(actual), len(set(actual)))

    def test_matched_initialization_and_fresh_instances(self):
        heads = [model(mode).head.weight.detach().clone() for mode in ["frozen", "partial", "full"]]
        self.assertTrue(all(torch.equal(heads[0], other) for other in heads))
        self.assertFalse(torch.equal(heads[0], model(seed=43).head.weight))
        first, second = model(), model()
        with torch.no_grad():
            first.head.weight.add_(1)
        self.assertFalse(torch.equal(first.head.weight, second.head.weight))

    def test_accumulation_including_incomplete_group(self):
        actual, reference = model(), model()
        opt_actual, opt_reference = make_optimizer(actual), make_optimizer(reference)
        rows = documents(5)
        outcome = train_epoch(actual, rows, opt_actual, accumulation=4, seed=99)
        order = list(range(5))
        random.Random(99).shuffle(order)
        reference.train()
        for indices in [order[:4], order[4:]]:
            opt_reference.zero_grad(set_to_none=True)
            losses = [F.cross_entropy(reference(rows[i]["document"]), torch.tensor([rows[i]["label"]])) for i in indices]
            torch.stack(losses).mean().backward()
            opt_reference.step()
        self.assertEqual(outcome["optimizer_steps"], 2)
        for a, b in zip(actual.parameters(), reference.parameters()):
            torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-6)

    def test_checkpoint_roundtrip(self):
        value = model()
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best.pt"
            save_checkpoint(value, checkpoint, 2, .3)
            expected = copy.deepcopy(value.state_dict())
            with torch.no_grad():
                value.head.weight.add_(5)
            metadata = restore_checkpoint(value, checkpoint)
            self.assertEqual(metadata["epoch"], 2)
            for name, parameter in value.state_dict().items():
                self.assertTrue(torch.equal(parameter, expected[name]))
            self.assertFalse(value.training)

    def test_validation_selection_earlier_tie_and_early_stop(self):
        config = dict(seed=42, max_epochs=5, patience=2, accumulation=4,
                      encoder_lr=2e-5, head_lr=.001, weight_decay=.01, run_kind="unit_test")
        rows = documents(1, "validation")
        predictions = pd.DataFrame([dict(record_id="validation_0", author=LABELS[0], predicted_author=LABELS[0])])
        scores = [(dict(loss=1., accuracy=.5, macro_f1=s), predictions) for s in [.5, .5, .4]]
        with tempfile.TemporaryDirectory() as directory, patch("src.minilm_training.evaluate_documents", side_effect=scores) as measured:
            output = Path(directory) / "run"
            status, history = fit(model("frozen"), documents(1), rows, LABELS, config, output)
            self.assertEqual(status["selected_epoch"], 1)
            self.assertEqual(status["epochs_completed"], 3)
            self.assertFalse(status["test_evaluated"])
            self.assertTrue(all(call.args[1] is rows for call in measured.call_args_list))
            with self.assertRaises(FileExistsError):
                fit(model(), documents(1), rows, LABELS, config, output)
            with self.assertRaises(ValueError):
                fit(model(), documents(1), documents(1, "test"), LABELS, config, Path(directory) / "bad")
            shared = copy.deepcopy(rows)
            shared[0]["record_id"] = "train_0"
            with self.assertRaises(ValueError):
                fit(model(), documents(1), shared, LABELS, config, Path(directory) / "overlap")

    def test_author_mapping_and_cached_mode_guard(self):
        frame = pd.DataFrame([dict(record_id="id", author=LABELS[5], split="train", text="words here")])
        row = prepare_documents(frame, TinyTokenizer(), LABELS)[0]
        self.assertEqual(row["label"], 5)
        frame.loc[0, "author"] = "unknown"
        with self.assertRaises(ValueError):
            prepare_documents(frame, TinyTokenizer(), LABELS)
        cached = {"embedding": np.ones(384, dtype=np.float32) / np.sqrt(384)}
        self.assertEqual(tuple(model("frozen")(cached).shape), (1, 13))
        for mode in ["partial", "full"]:
            with self.assertRaises(ValueError):
                model(mode)(cached)

    @unittest.skipUnless(all((ROOT/f'data/{d}/local/primary_document_pool.jsonl').is_file() for d in ['guardian_prepared','reuters_prepared']), "Authorized local pool/cache absent in publication view")
    def test_fixed_protocols_labels_and_no_official_test_in_development(self):
        for protocol, counts in [("guardian_A", (97, 78, 109)), ("guardian_B", (97, 78, 109)), ("reuters", (503, 130, 636))]:
            development, labels, _ = load_protocol(ROOT, protocol)
            final, final_labels, _ = load_protocol(ROOT, protocol, ("test",))
            self.assertEqual(labels, sorted(labels))
            self.assertEqual(labels, final_labels)
            self.assertEqual([len(development["train"]), len(development["validation"]), len(final["test"])], list(counts))
            self.assertFalse(set(pd.concat(development.values()).record_id) & set(final["test"].record_id))

    def test_gradient_flow_from_every_encoder_chunk_batch(self):
        value = model("full")
        outputs = []
        def retain(module, inputs, output):
            output.last_hidden_state.retain_grad()
            outputs.append(output.last_hidden_state)
        handle = value.encoder.register_forward_hook(retain)
        article = tokenize_document(" ".join(["word"] * 600), TinyTokenizer())
        F.cross_entropy(value(article), torch.tensor([2])).backward()
        handle.remove()
        self.assertEqual(len(outputs), 3)
        self.assertTrue(all(o.grad is not None and o.grad.abs().sum() > 0 for o in outputs))

    def test_cli_default_is_plan_only_and_template_disabled(self):
        import contextlib
        import io
        import importlib.util
        import sys
        spec = importlib.util.spec_from_file_location("run_minilm", ROOT / "scripts/run_minilm.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        captured = io.StringIO()
        with patch.object(sys, "argv", ["run_minilm.py"]), patch.object(module, "run_training") as training, contextlib.redirect_stdout(captured):
            module.main()
        training.assert_not_called()
        self.assertEqual(json.loads(captured.getvalue())["action"], "plan_only_no_training")
        notebook = json.loads((ROOT / "notebooks/08_minilm_finetuning.ipynb").read_text())
        sources = "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")
        self.assertIn("RUN_OFFICIAL_TRAINING = False", sources)
        self.assertIn("RUN_FINAL_TEST = False", sources)
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "notebook", "exec")
                self.assertIsNone(cell["execution_count"])
                self.assertFalse(cell["outputs"])

    def test_fifteen_run_matrix(self):
        count = 0
        plan = json.loads((ROOT / "configs/minilm_finetuning.json").read_text())
        outputs = set()
        for protocol, settings in plan["protocols"].items():
            for seed in settings["seeds"]:
                for mode in plan["modes"]:
                    _, output = experiment_configuration(ROOT, protocol, mode, seed)
                    outputs.add(str(output))
                    count += 1
        self.assertEqual(count, 15)
        self.assertEqual(len(outputs), 15)
        with self.assertRaises(ValueError):
            experiment_configuration(ROOT, "guardian_A", "full", 43)


if __name__ == "__main__":
    unittest.main()
