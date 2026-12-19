# Phase 2C: document-level MiniLM implementation

Implementation and bounded verification only. **The 15 official runs have not started.**
Use `.venv_reuters/Scripts/python.exe`; CPU FP32, four Torch threads, deterministic algorithms.
Existing dataset-usage caveats remain documented in the earlier licensing review; this phase does not resolve or reopen them.

## Phase 2B checkpoint

Phase 2B is committed locally as `2a34649b6cbb200c4a6dc0ad24daeaeb34c9a39a`.
Development continues on `implementation/minilm-document-finetuning`. No push is performed.
The original 24 tests passed before implementation, and 810 protected historical files matched their hashes.

The 391 cleaned reuse-candidate pairs are a **union**, not 391 confirmed duplicate articles:
20 are confirmed normalized repeats, and 371 are other substantial lexical-reuse risks.
Eleven candidate pairs cross the original official partitions; one crosses authors. These are overlapping subsets of the 391 pairs.
The selected authors lose 31 articles: 30 redundant within-partition copies and one article in a quarantined cross-partition/cross-author component.
These article counts must not be compared directly with pair counts.
Conservative connected-component handling leaves zero retained flagged pairs, including no retained confirmed duplicates across experimental splits.
The remaining 371 candidate pair identities were not exhaustively manually adjudicated, but none survives as a retained pair. The heuristic audit cannot rule out every possible paraphrase or unflagged reuse.

Author selection uses only metadata/quality eligibility, never model outcomes: select complete usable 50+50 authors lexicographically, then fill by descending minimum usable partition count, descending total usable count, and lexical author name; require at least 20 usable articles per partition and retain 13 authors. Only MatthewBunce retains all 100 original articles.

| Author | Train | Validation | Test |
|---|---:|---:|---:|
| JaneMacartney |38|10|49|
| JimGilchrist |39|10|50|
| KarlPenhaul |38|10|50|
| KevinDrawbaugh |39|10|48|
| LydiaZajc |38|10|49|
| LynnleyBrowning |38|10|48|
| MatthewBunce |40|10|50|
| MureDickie |39|10|48|
| PeterHumphrey |40|10|48|
| ScottHillis |38|10|48|
| SimonCowell |39|10|50|
| TanEeLyn |39|10|50|
| TimFarrand |38|10|48|
| **Total** |**503**|**130**|**636**|

All Reuters development articles originate in C50train; all final-test articles originate in C50test. No original test article enters development. Raw archive and cleaned article bodies remain ignored by Git.

## Shared model and scientific processing

Pinned model: `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
Local safetensors only; no download or new architecture. All modes use `Linear(384, 13)` and identical head initialization for matched seeds.

Tokenize the complete article without truncation; split into consecutive, nonoverlapping groups of at most 254 content tokens. Add two special tokens for at most 256 total. Encode every chunk, mask padding from mean pooling (special tokens remain included), L2-normalize each chunk, average chunks weighted by content-token counts, and L2-normalize the resulting document. The linear head returns one vector of 13 logits, and cross entropy produces one loss per article. Empty text is an error. The Torch aggregation preserves gradients through every chunk.

The unused BERT pooler is omitted: historical embeddings use only `last_hidden_state`, not `pooler_output`. This removes 147,840 inactive parameters without changing the document representation. Exact real-model counts are exported in `audits/minilm_phase2c/smoke_results.csv`.

Frozen mode trains only the head; partial mode trains the last two of six Transformer blocks and the head; full mode trains all retained encoder parameters and the head. Frozen components stay in evaluation mode, including the first four blocks in partial mode. Active components use training mode, and all components use evaluation mode for validation/testing.

Historical Guardian frozen embeddings are optional, read-only, and verified against their full model/tokenizer artifact hashes, configuration, input-pool hash, matrix hash, dimensions, IDs and unit norms. Numerical equivalence is checked in integration verification. Adaptation modes explicitly reject cached embeddings. Reuters uses fresh encoding; tokenized inputs are held in memory for each run.

## Training, configuration and separation of testing

`configs/minilm_finetuning.json` defines 15 runs: Guardian A and B each have frozen/partial/full at seed 42 (six exploratory single-seed runs); Reuters has all three modes at seeds 42, 43, 44 (nine runs). Eventually report Reuters individual scores, mean and sample standard deviation. No MPNet runs are added.

AdamW: encoder LR 2e-5, head LR 1e-3, weight decay 0.01; maximum five epochs; early stopping after two nonimproving epochs. Deterministic per-epoch document shuffling. One-document microbatches; accumulate four documents. Divide each loss by the **actual group size**, including the final incomplete group, before backward and one optimizer step. This equals an arithmetic mean of document losses in each effective batch.

Select checkpoints by validation macro-F1 across all 13 authors, zero division = 0. Strict improvement preserves the earliest epoch on ties. Restore the selected checkpoint after stopping. Training and validation losses, accuracy, macro-F1 and timing are recorded every epoch. Test labels and test predictions are absent from `fit` and `run_training`.

Configuration combines protocol, mode, seed, learning rates, epoch/patience/accumulation settings, label mapping, prepared input hashes, model revision/weights hash, parameter counts, source hashes and software versions. Run outputs are isolated at:
`results/minilm_finetuning/{dataset}/{protocol}/{mode}/seed_{seed}/`.
Any existing run directory, even an interrupted one, prevents overwriting.

Future outputs: configuration.json, history.csv, best_validation_metrics.json, best_validation_predictions.csv, best_checkpoint.pt, status.json with selected epoch/runtime/checkpoint SHA-256. A separate explicit final-test action restores the chosen checkpoint and writes metrics, 13-author report, per-author table, article predictions, confusion CSV and PNG. It verifies checkpoint, data and model hashes, rejects repeat evaluation, and never changes selected settings. Checkpoints and token caches are excluded from Git.

## Entry points (for Phase 2D, after approval)

Plan only, safe now:
```powershell
.venv_reuters\Scripts\python.exe -B scripts/run_minilm.py --protocol reuters --mode partial --seed 42
```
The command defaults to **no training**. Future explicit `--train` and separate `--evaluate-test RUN_DIRECTORY` flags are implemented, but neither was used during this phase. Optional `--frozen-cache` is valid only for frozen Guardian runs. Five scalar training overrides and an output-root override are supported.

`notebooks/08_minilm_finetuning.ipynb` is an educational template. Its official execution switches default to false. It has not run official training.

## Verification and practical limits

Synthetic unit tests check chunk coverage, padding exclusion, differentiable aggregation, one loss/prediction per article, mode-specific gradients and updates, optimizer groups, reproducible fresh heads, exact accumulation with a final singleton, checkpoint round trips, early ties/stopping, overwrite protection, label mapping and fixed split isolation.

`scripts/verify_minilm.py` runs six bounded real-document checks (three modes for each dataset), each with two training articles, one temporary holdout, one epoch and one optimizer step. Every selected article originates in the original training split. Guardian selections additionally lie in the intersection of A/B training IDs. Temporary holdouts are not official validation or test articles. Verification checkpoint files are deleted; their scores are **not scientific experiment results**.

See `audits/minilm_phase2c/` for selected IDs, finite training/holdout losses, parameter counts, preservation and gradient checks, exact checkpoint restoration, wall times and memory. Process peak memory is cumulative and includes temporary verification snapshots. Runtime projections linearly extrapolate these few representative documents to five epochs for all 15 runs; they are estimates, not promises. Allow 30-100% overhead for article-length variation, laptop throttling, loading and checkpoint IO; early stopping and optional Guardian frozen cache reuse may reduce runtime. Checkpoints contain model weights and selection metadata, not optimizer/RNG resume state; exact interrupted-training resumption is outside this phase. FP32 gradients are retained across all article chunks, so memory grows with article length.

**Stop here: Phase 2D official training requires approval.**

## Actual Phase 2C verification results

All **39 tests passed** (24 existing plus 15 new), with no failures/skips. `pip check` found no broken requirements. All 810 historical hashes and all 264 files in the Phase 2B Git checkpoint match exactly. Six bounded integration runs passed, no official test article was used, and no official output run exists.

| Mode | Total parameters | Trainable parameters | Guardian train seconds/article | Reuters train seconds/article |
|---|---:|---:|---:|---:|
| Frozen |22,570,381|5,005|0.335|0.221|
| Partial |22,570,381|3,553,933|0.829|0.437|
| Full |22,570,381|22,570,381|1.910|1.042|

The trainable encoder counts are 0 / 3,548,928 / 22,565,376; the identical head has 5,005 parameters. Frozen Guardian cache agreement: maximum absolute difference 2.24e-8. All tested trainable gradients were finite, frozen tensors were unchanged, active tensors updated, and restored checkpoint logits matched exactly. Six smoke runs took 2.29-6.44 seconds each including loading/checkpoint checks, excluding initial selection tokenization. Process peak working set rose to 1,553 MiB (1.52 GiB); this is cumulative and includes verification snapshots, not six independent mode peaks. Tiny temporary holdouts contain one author each, so sklearn emits an expected predicted-class warning; these engineering checks do not measure classification quality.

The five-epoch train/validation estimate for all 15 runs is **4.77 hours**. Adding a single final test inference per run (estimated from training-only holdout timings) gives the total in `verification.json`; no official test article was processed for this estimate. With 30-100% overhead, budget approximately **6.5-10 hours**. Frozen cache reuse and early stopping can reduce this; longer articles and sustained CPU throttling can increase it. These are sample-based projections, not a hardware guarantee.

New files only: three `src/minilm_*.py` modules, two scripts, one compact JSON configuration, one notebook template, one test module, this document, verification tables/logs under `audits/minilm_phase2c/`, and a results-local `.gitignore`. The implementation uses one model class and plain functions, with one shared loop for both datasets and all modes. No historical file was modified. Phase 2C changes remain uncommitted on their development branch for review; main and the remote were not changed.
