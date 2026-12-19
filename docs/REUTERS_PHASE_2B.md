# Phase 2B: Reuters preparation and isolated CPU environment

This phase prepares data and records a future experiment plan. It does not train official
models, generate Reuters embeddings, tune classifiers or evaluate test performance.
Guardian remains the primary style-versus-topic benchmark. Reuters is a separate larger-data
attribution study; dataset differences do not isolate the effect of sample size.

## Source and rights

Official dataset: https://archive.ics.uci.edu/dataset/217/reuter+50+50
Archive: https://archive.ics.uci.edu/ml/machine-learning-databases/00217/C50.zip
Citation: Liu, Z. (2006). Reuter_50_50 [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5DS42

UCI publishes this dataset under Creative Commons Attribution 4.0 International:
https://creativecommons.org/licenses/by/4.0/
Retain appropriate credit, the license link and notices describing modifications; do not
imply endorsement or impose conflicting additional restrictions on licensed material.
The corpus derives from Reuters RCV1; public availability by itself is not the rights basis.
The institutional license statement is cached with source documentation. As requested,
article bodies and the source archive remain local and ignored while redistribution review
is kept separate from this preparation phase. No Guardian usage caveat is changed.

`audits/reuters_c50/provenance.json` records UTC download date, 8194031 archive bytes,
SHA-256 `d1de4af0f439c9ffd097dc30ea15fb22cb015e1cbfde986bb5da0622904dbd0d`, and CRC verification.
Original files are preserved in the ZIP; only derived copies are cleaned.

## Reproduce preparation

From the project root, using the isolated environment described below:

```powershell
.\.venv_reuters\Scripts\python.exe -B scripts/prepare_reuters.py --download
```

`--download` obtains the official hash-pinned archive when missing; an existing archive is
verified, never overwritten. Without this flag, preparation requires the local snapshot.
This command writes only new Reuters audit/preparation artifacts. It does not touch Guardian.
The complete 5000-article corpus is audited for quality and metadata-based author selection;
there is no 50-author experimental manifest, classifier or embedding run.

Read `audits/reuters_c50/AUDIT_REPORT.md`, `data/reuters_prepared/PROTOCOL.md`, the policy JSON,
record-decision ledger and author-eligibility table before using the prepared texts.
The source archive and article-bearing local directories are ignored through directory-local
`.gitignore` files. The new environment is excluded in `.git/info/exclude`, preserving the
historical root `.gitignore` byte-for-byte. Exclude `.venv_reuters/` explicitly when copying
or packaging a workspace outside Git.

## Isolated CPU installation

Use Python 3.11 (the local interpreter is 3.11.4). Do not use `--system-site-packages`:

```powershell
python -m venv .venv_reuters
.\.venv_reuters\Scripts\python.exe -m pip install -r requirements/reuters_cpu.txt
.\.venv_reuters\Scripts\python.exe -m pip check
.\.venv_reuters\Scripts\python.exe -B scripts/verify_reuters_environment.py
.\.venv_reuters\Scripts\python.exe -B -m unittest discover -s tests -v
```

The environment deliberately omits torchvision, TensorFlow and Flax. Text-only MiniLM and
MPNet use the pinned PyTorch CPU backend. No monkey patch is part of the environment or
verification script. Historical environments and dependency records are unchanged.
`requirements/reuters_cpu_lock.txt` records all installed dependency versions after successful
verification. Use the lock file for exact environment reproduction after the initial install.

The verification script uses synthetic sentences only: it checks normal pinned MiniLM loading,
FP32 forward/backward graphs for the three freeze modes, and a short historical MPNet forward
pass through the existing adapter. It never calls an optimizer step, computes corpus metrics,
saves trained weights, writes embeddings or accesses Reuters test articles.

## Future six-configuration comparison (not executed)

1. Word TF-IDF + Logistic Regression: historical unigram configuration, training-only fitting.
2. Existing 93 stylometric features + training-only StandardScaler + Logistic Regression.
3. Frozen pinned MiniLM document vectors + training-only StandardScaler + Logistic Regression.
4. Frozen MiniLM + trainable linear author head.
5. Final two MiniLM blocks + the same head.
6. Full MiniLM + the same head.

The three classical classifiers use C candidates `[0.1, 1, 10]`; validation macro-F1 chooses C.
TF-IDF/stylometry retain accuracy then smaller C as tie breaks; MiniLM-LR retains smaller C only.
Do not refit on training plus validation. Do not train a Reuters MPNet model. Historical
Guardian MPNet artifacts remain preserved and regression-tested.

For neural comparisons, each document has a 384-dimensional vector and a `Linear(384, 13)`
head without an added hidden layer or head dropout. All three variants use the same tokenizer,
pretrained revision, pooling, head initialization for a given seed, input documents and loss.
No StandardScaler is applied in the neural variants; their frozen-head control separates
classifier changes from encoder adaptation. Comparison with the historical scaled LR pipeline
must acknowledge this distinction.

- MiniLM checkpoint: `sentence-transformers/all-MiniLM-L6-v2` at
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
- CPU float32; deterministic settings where supported; four CPU threads.
- All parameters frozen in configuration 4 except the head.
- Blocks 4 and 5 (zero-indexed) trainable in configuration 5; embeddings and blocks 0-3 frozen.
  Frozen blocks remain in evaluation mode; trainable blocks use training mode.
- All encoder parameters trainable in configuration 6. The existing backbone pooler is not
  the document representation; masked token pooling uses `last_hidden_state`.
- AdamW: encoder learning rate 2e-5, head learning rate 1e-3, weight decay 0.01.
- Maximum five epochs; validation macro-F1 after each epoch; patience two.
  An exact score tie retains the earlier checkpoint; tests never choose a checkpoint.
- Seeds 42, 43, 44; reload pristine pretrained weights and create a fresh head for every run.
- One document per microbatch; accumulate four document losses per optimizer step.
  Divide the final shorter accumulation group by its actual document count.
- One mean cross-entropy loss per article, with no extra chunk-count weighting.
- Keep per-seed results and report all seeds; never select the best test seed.

## Complete-document handling

Assignments are fixed before tokenization. Tokenize without truncation, split token IDs into
at most 254 article tokens, and add the model's two special tokens for a total limit of 256.
Keep the short last chunk. Masked mean pooling includes non-padding special-token states,
followed by chunk L2 normalization. Token-count-weight normalized chunk vectors, then
L2-normalize the document vector, matching the existing frozen pipeline's mathematical policy.
The neural implementation must use differentiable PyTorch operations for the complete path.
Floating-point comparisons to the historical NumPy aggregation should use an explicit tolerance.

Concatenate/aggregate all chunks of one document before its single author loss. Long documents
therefore do not become multiple separately weighted training examples. Small chunk batches
reduce immediate tensors but retain contributing graphs until the document loss is backpropagated.
Do not reuse frozen document caches after encoder weights change. Cache only tokenizer-dependent
inputs across fine-tuning epochs; evaluate each article once with the selected checkpoint.

## Proposed within-Reuters learning curves (not executed)

Use nested per-author training budgets of 10, 20, 30 and all available training articles.
Order each author's training IDs with a separately declared fixed seed, then take prefixes.
Keep the prepared validation and test sets identical for every budget, model and seed.
All authors must remain represented. The actual maximum budget is the retained training set,
not an invented 520 articles. Do not include validation/test records to fill a budget.
A sensible first curve uses partial MiniLM and the frozen reference rather than every model.
The subset seed and neural initialization seed have separate roles and must both be recorded.

There are no reliable article-level topic labels in the distributed C50 files. CCAT is source
provenance, not a fabricated per-record three-topic annotation. No Reuters cross-topic protocol
is proposed. Author/topic beats, newsroom conventions and repeated events can still confound
attribution despite cleaning. Larger Reuters performance cannot be attributed solely to size.
