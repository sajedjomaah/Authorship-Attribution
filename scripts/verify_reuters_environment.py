"""Synthetic CPU forward/backward checks only; no optimizer steps or corpus evaluation."""
import gc
import importlib.util
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import transformers
from transformers import AutoModel, AutoTokenizer
from src.transformer_embeddings import MODEL_NAME, MODEL_REVISION
from src.mpnet_embeddings import (MODEL_REVISION as MPNET_REVISION,
                                  encode_document as encode_mpnet_document)


def main():
    prefix = Path(sys.prefix).resolve()
    assert sys.prefix != sys.base_prefix, "Use the isolated Reuters environment."
    assert "include-system-site-packages = false" in (prefix / "pyvenv.cfg").read_text().lower()
    assert Path(torch.__file__).resolve().is_relative_to(prefix)
    assert Path(transformers.__file__).resolve().is_relative_to(prefix)
    assert importlib.util.find_spec("torchvision") is None, "A text-only environment needs no torchvision."
    assert torch.__version__ == "2.6.0+cpu"
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    directory = ROOT / "models/transformer_embeddings" / MODEL_REVISION
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=False,
                                      use_safetensors=True).to("cpu")
    batch = tokenizer(["This synthetic sentence tests the encoder.", "Another short sentence tests gradients."],
                      padding=True, truncation=False, return_tensors="pt")
    checks = {}
    for mode in ["frozen", "partial_last_two", "full"]:
        torch.manual_seed(42)
        model.zero_grad(set_to_none=True)
        model.requires_grad_(mode == "full")
        model.eval()
        if mode == "partial_last_two":
            for layer in model.encoder.layer[-2:]:
                layer.requires_grad_(True)
                layer.train()
        elif mode == "full":
            model.train()
        head = torch.nn.Linear(384, 13)
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        document = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), p=2, dim=1)
        logits = head(document)
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1]))
        loss.backward()  # Graph verification only; no optimizer or parameter update.
        assert logits.shape == (2, 13) and torch.isfinite(loss)
        assert all(p.dtype == torch.float32 for p in model.parameters())
        assert head.weight.grad is not None and torch.isfinite(head.weight.grad).all()
        gradients = [name for name, parameter in model.named_parameters() if parameter.grad is not None]
        assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
        if mode == "frozen":
            assert not gradients
        elif mode == "partial_last_two":
            assert gradients and all(name.startswith(("encoder.layer.4.", "encoder.layer.5.")) for name in gradients)
        else:
            assert "embeddings.word_embeddings.weight" in gradients
        checks[mode] = dict(logit_shape=list(logits.shape), finite_loss=True, head_gradient=True,
                            encoder_parameters_with_gradient=len(gradients), optimizer_steps=0)
    del model, head, hidden, document, logits, loss, batch
    gc.collect()
    directory = ROOT / "models/mpnet_embeddings" / MPNET_REVISION
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    model = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=False,
                                      use_safetensors=True).to("cpu")
    model.requires_grad_(False)
    model.eval()
    vector, info = encode_mpnet_document("A synthetic sentence verifies historical MPNet compatibility.",
                                        tokenizer, model, 382, 384, batch_size=1)
    assert vector.shape == (768,) and np.isfinite(vector).all()
    assert np.isclose(np.linalg.norm(vector), 1, atol=1e-5)
    report = dict(status="passed", python=platform.python_version(), executable=sys.executable,
        system_site_packages=False, torchvision_installed=False, torch=torch.__version__,
        transformers=transformers.__version__, device="cpu", dtype="float32", cuda_available=torch.cuda.is_available(),
        minilm_model=MODEL_NAME, minilm_revision=MODEL_REVISION, synthetic_gradient_checks=checks,
        mpnet_revision=MPNET_REVISION, mpnet_synthetic_forward_shape=list(vector.shape),
        official_training_performed=False, reuters_embeddings_generated=False, monkey_patches_used=False)
    path = ROOT / "audits/reuters_c50/environment_verification.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
