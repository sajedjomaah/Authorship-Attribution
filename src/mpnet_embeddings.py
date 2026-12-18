"""MPNet compatibility adapter reusing the unchanged Phase 5 inference/cache code."""

from src.transformer_embeddings import (
    split_token_ids,
    weighted_document_embedding,
    encode_document as _encode_document,
    cached_document_embedding as _cached_document_embedding,
)

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
MODEL_REVISION = "e8c3b32edf5434bc2275fc9bab85f82640a19130"


class MPNetTokenizerAdapter:
    """MPNet has no token-type input; suppress it in the shared preparation step.

    The Phase 5 implementation requests token_type_ids for BERT. MPNet does not
    accept this argument in its forward pass. All actual tokenization, special
    tokens and padding still come from MPNet's own pinned tokenizer.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, *args, **kwargs):
        return self.tokenizer(*args, **kwargs)

    def prepare_for_model(self, *args, **kwargs):
        kwargs["return_token_type_ids"] = False
        return self.tokenizer.prepare_for_model(*args, **kwargs)

    def pad(self, *args, **kwargs):
        return self.tokenizer.pad(*args, **kwargs)


def encode_document(text, tokenizer, model, content_limit, max_length, batch_size=4):
    return _encode_document(text, MPNetTokenizerAdapter(tokenizer), model,
                            content_limit, max_length, batch_size=batch_size)


def cached_document_embedding(record_id, text, clean_sha256, config, cache_dir,
                              tokenizer, model, batch_size=4):
    return _cached_document_embedding(record_id, text, clean_sha256, config, cache_dir,
                                      MPNetTokenizerAdapter(tokenizer), model,
                                      batch_size=batch_size)
