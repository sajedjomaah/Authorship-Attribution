"""One document-level MiniLM classifier, with three explicit freezing modes."""
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.transformer_embeddings import MODEL_NAME, MODEL_REVISION, split_token_ids


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)


def tokenize_document(text, tokenizer):
    """Cover each article token once; 254 content tokens plus two special tokens."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Missing or blank document.")
    if tokenizer.num_special_tokens_to_add(pair=False) != 2:
        raise ValueError("The pinned MiniLM tokenizer must add two special tokens.")
    ids = tokenizer(text, add_special_tokens=False, truncation=False,
                    return_attention_mask=False, return_token_type_ids=False, verbose=False)["input_ids"]
    pieces = split_token_ids(ids, 254)
    chunks = [tokenizer.prepare_for_model(piece, add_special_tokens=True, truncation=False,
              return_attention_mask=True, return_token_type_ids=True) for piece in pieces]
    if any(len(chunk["input_ids"]) > 256 for chunk in chunks):
        raise ValueError("Chunk exceeds the fixed sequence limit.")
    return dict(chunks=chunks, token_counts=[len(piece) for piece in pieces], token_count=len(ids))


def pool_hidden_states(hidden, attention_mask):
    """Exclude padding; include special tokens, then normalize each chunk."""
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
    return F.normalize(pooled, p=2, dim=1)


def aggregate_chunks(vectors, token_counts):
    """Differentiable token-weighted mean and document L2 normalization."""
    weights = torch.as_tensor(token_counts, dtype=vectors.dtype, device=vectors.device)
    if vectors.ndim != 2 or len(vectors) != len(weights) or not bool((weights > 0).all()):
        raise ValueError("Invalid chunk vectors or article-token counts.")
    document = (vectors * weights[:, None]).sum(0) / weights.sum()
    if not bool(torch.isfinite(document).all()) or not bool(torch.linalg.vector_norm(document) > 0):
        raise ValueError("Invalid document embedding.")
    return F.normalize(document, p=2, dim=0)


class MiniLMDocumentClassifier(nn.Module):
    """The single necessary model class: pretrained backbone plus Linear(384, 13)."""
    def __init__(self, encoder, tokenizer, mode, seed=42, chunk_batch_size=4):
        super().__init__()
        if mode not in ["frozen", "partial", "full"] or chunk_batch_size < 1:
            raise ValueError("Choose frozen/partial/full and a positive chunk batch size.")
        if encoder.config.hidden_size != 384 or len(encoder.encoder.layer) != 6:
            raise ValueError("Expected the six-block, 384-dimensional pinned MiniLM.")
        self.encoder, self.tokenizer, self.mode = encoder, tokenizer, mode
        self.chunk_batch_size = chunk_batch_size
        # The historical document pipeline never uses BERT's pooler_output.
        # Omit that unused component so full-mode trainable counts have no dead pooler.
        if hasattr(self.encoder, "pooler"):
            self.encoder.pooler = None
        torch.manual_seed(seed)  # Matched heads, independent of backbone loading/freezing.
        self.head = nn.Linear(384, 13)
        self.encoder.requires_grad_(mode == "full")
        if mode == "partial":
            for layer in self.encoder.encoder.layer[-2:]:
                layer.requires_grad_(True)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if mode and self.mode != "full":
            self.encoder.eval()
            if self.mode == "partial":
                for layer in self.encoder.encoder.layer[-2:]:
                    layer.train()
        return self

    def document_embedding(self, document):
        if "embedding" in document:
            if self.mode != "frozen":
                raise ValueError("Cached embeddings are forbidden during encoder adaptation.")
            vector = torch.as_tensor(document["embedding"], dtype=torch.float32)
            if vector.shape != (384,) or not torch.isfinite(vector).all() or not torch.isclose(vector.norm(), torch.tensor(1.), atol=1e-5):
                raise ValueError("Invalid verified frozen embedding.")
            return vector.detach()
        vectors = []
        chunks = document["chunks"]
        for start in range(0, len(chunks), self.chunk_batch_size):
            batch = self.tokenizer.pad(chunks[start:start + self.chunk_batch_size], padding=True, return_tensors="pt")
            with torch.set_grad_enabled(torch.is_grad_enabled() and self.mode != "frozen"):
                hidden = self.encoder(**batch).last_hidden_state
                vectors.append(pool_hidden_states(hidden, batch["attention_mask"]))
        return aggregate_chunks(torch.cat(vectors), document["token_counts"])

    def forward(self, document):
        return self.head(self.document_embedding(document).unsqueeze(0))


def load_classifier(root, mode, seed=42, chunk_batch_size=4):
    """Local pinned weights only; no downloads, image packages, or monkey patches."""
    from transformers import AutoModel, AutoTokenizer
    set_seed(seed)
    directory = root / "models/transformer_embeddings" / MODEL_REVISION
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    encoder = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=False,
                                        use_safetensors=True)
    return MiniLMDocumentClassifier(encoder, tokenizer, mode, seed, chunk_batch_size)


def parameter_counts(model):
    return dict(total=sum(p.numel() for p in model.parameters()),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                encoder=sum(p.numel() for p in model.encoder.parameters()),
                trainable_encoder=sum(p.numel() for p in model.encoder.parameters() if p.requires_grad),
                head=sum(p.numel() for p in model.head.parameters()))


def make_optimizer(model, encoder_lr=2e-5, head_lr=1e-3, weight_decay=.01):
    groups = [{"params": list(model.head.parameters()), "lr": head_lr, "name": "head"}]
    trainable_encoder = [p for p in model.encoder.parameters() if p.requires_grad]
    if trainable_encoder:
        groups.append({"params": trainable_encoder, "lr": encoder_lr, "name": "encoder"})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)
