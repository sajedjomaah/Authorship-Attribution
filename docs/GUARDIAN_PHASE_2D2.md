# Phase 2D.2: six official Guardian neural runs

Scope: Guardian A/B each at seed 42, with frozen, partial and full MiniLM training. These are exploratory single-seed extensions: historical Guardian test results have already been examined. No Reuters neural run, additional seed, hyperparameter search, masking, dataset-size learning curve, MPNet experiment or final-deliverable rebuild is included.

## Preservation and inputs

Before execution, all 43 existing tests passed and protected files matched: 810 historical files, 264 Phase 2B files and 282 files in the Phase 2C checkpoint. Phase 2D.1 was committed locally as `d854d9e6ecd9459d1fd8fc0b94db866471b11a45`; development continues on `experiments/guardian-neural`. No push is performed.

Both protocols use the original 13-author Guardian pool and manifests: 97 train / 78 validation / 109 test. The existing loaders verify prepared artifact hashes, each document hash, one-to-one record identity, author coverage and fixed split assignments. No text or manifest is modified. Existing dataset-usage uncertainty remains documented in the earlier licensing review.

## Fixed architecture and optimization

Model: `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Local artifacts are verified against historical model/tokenizer hashes before each training run. All modes use Linear(384,13), initialized identically at matched seed 42. The unused BERT pooler remains omitted as in Phase 2C.

| Mode | Total parameters | Trainable parameters | Trainable encoder |
|---|---:|---:|---:|
| Frozen |22,570,381|5,005|0|
| Partial |22,570,381|3,553,933|3,548,928|
| Full |22,570,381|22,570,381|22,565,376|

Frozen mode trains the head only. Partial mode freezes embeddings and blocks 1-4, adapting blocks 5-6 plus the head. Full mode trains the complete retained encoder and head. Frozen modules stay in evaluation mode. All modes use eval/no-gradient inference for validation/testing.

Complete article tokenization without truncation; nonoverlapping chunks of 254 content tokens plus two special tokens; masked mean pooling excludes padding and includes special tokens; chunk L2 normalization; content-token-weighted mean; document L2 normalization; one head prediction and cross-entropy loss per article. Fine-tuning retains gradients through all chunks. Blank texts are errors.

Use the unchanged Phase 2C implementation: AdamW, encoder LR 2e-5, head LR 1e-3, weight decay 0.01, maximum five epochs, patience two, one-document microbatches and four-document accumulation. The final singleton group is divided by its actual size. CPU FP32, four Torch threads, deterministic algorithms and fixed seeds. Strict validation macro-F1 improvement saves a checkpoint; ties retain the earlier epoch; restore the selected checkpoint. No setting is changed based on results.

Frozen runs reuse the approved, verified historical document embeddings to avoid repeated identical encoder inference. Cache identity/configuration, pool hashes, artifact hashes and numerical equivalence were verified. Fine-tuning modes never reuse frozen embeddings. This optimization preserves the defined frozen feature pipeline but makes frozen-head runtime much smaller than fresh encoding; comparisons must distinguish cached training from encoder inference costs.

## Execution and monitoring

`scripts/run_guardian_neural.py` orchestrates exactly six runs sequentially in separate child processes. The training loop/model source is unchanged. Each run checks fixed configuration, input hashes, dimensions, parameter counts, freezing flags and unused output directory before training. Initial heads and per-parameter hashes are recorded. The selected checkpoint is checked for finite tensors, correct earliest-best epoch and exact preservation of every frozen parameter. Adapted tensors/head updates are confirmed.

The existing run directories are:
`results/minilm_finetuning/guardian/{A,B}/{frozen,partial,full}/seed_42/`.
Completed histories/checkpoints are saved immediately. Existing run directories are never overwritten. Child stdout/stderr, one-second sampled RSS/system memory, process peak working set and stage wall times are saved under `results/guardian_neural/logs/`. Child-reported peak working sets complement sampling and include loading and verification overhead. Failed runs stop the coordinator and retain logs; no silent configuration correction or retry occurs.

All six training runs finish before `results/guardian_neural/selection_lock.json` freezes selected epochs, validation scores, checkpoint/configuration/history hashes and the common initial head hash. No official test scoring occurs before this lock. Separate final-test actions restore each selected checkpoint, verify identities/hashes and export metrics/reports/predictions/confusion CSV+PNG. Weighted-F1 and forward-inference timing are added around the unchanged shared evaluator. Agg is selected explicitly for noninteractive plotting.

After selection, training-set evaluation is diagnostic only: it measures selected-checkpoint train/validation/test gaps without any additional optimizer update or selection decision. Per-run histories contain online training loss and evaluation-mode validation loss; their difference also reflects dropout and within-epoch parameter changes. The post-selection train metrics provide a cleaner same-checkpoint diagnostic.

## Reproducibility and interpretation

Configurations contain label mapping, source and input hashes, model revision and software versions. Selected checkpoints are local-only `.pt` files, excluded by the existing results ignore rules. Public result metadata contains IDs/labels/metrics, never article bodies. Logs preserve technical problems if any. No historical Guardian, MPNet or Reuters baseline artifact is overwritten.

`notebooks/10_guardian_neural_results.ipynb` reads completed artifacts without fitting, independently verifies exports, creates the complete 12-row comparison, epoch learning curves, generalization-gap tables and author-level analysis. These are epoch curves from the six authorized histories, not dataset-size learning curves.

The comparison includes historical TF-IDF-LR, stylometry-LR, frozen MiniLM-LR, frozen MiniLM head, partial and full fine-tuning for A and B. Frozen-head versus Logistic Regression is also an optimization/scaling comparison: historical LR uses standardized features and validation-selected C, while the approved neural head uses the fixed AdamW budget and no scaler. Their difference is not a pure representation effect.

Single-seed results cannot establish statistical robustness. Different A/B test articles, small training sets, imbalance, topic/beat/editorial signals and earlier test inspection limit conclusions. Accuracy does not prove writing-style recognition, and fine-tuning need not improve performance. Retain all results regardless of ranking.

Stop after the six Guardian runs and verification. Phase 2D.3 Reuters neural training requires approval.

## Windows memory-monitoring correction

The Windows virtual-environment executable starts a Python worker behind a small launcher process. The coordinator's original sampled `rss_mib` therefore measures launcher RSS, not tensor memory. This was detected after the first frozen run; the actual worker already reports its own final Windows peak working set, so per-run peak measurements remain valid. `scripts/monitor_guardian_memory.py` adds one-second actual-worker sampling in `process_tree_memory.csv` from Guardian A partial onward, choosing the matching process with the largest RSS. No training process was restarted, and no scientific setting or Phase 2C source was changed. Use child-reported peak working sets for complete six-run comparisons, and process-tree samples for live curves; do not interpret launcher samples as model memory.

## Actual results and verification

All six runs and official test evaluations completed. All seven analysis-notebook code cells executed successfully. All 45 tests passed (43 existing and two coordinator safety tests), with zero failures/skips; pip check passed. Every checkpoint and exported prediction/report/confusion matrix was independently verified. Full content-token coverage was independently checked for all 284 articles.

| Protocol | Mode | Selected epoch | Validation macro-F1 | Test accuracy | Test macro-F1 | Weighted-F1 | Training action seconds | Test forward seconds | Training peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | frozen | 3 | 0.1502 | 16.51% | 0.1089 | 0.1011 | 17.06 | 0.08 | 723.22 |
| A | partial | 5 | 0.3185 | 22.94% | 0.1879 | 0.1922 | 466.09 | 60.32 | 1193.47 |
| A | full | 5 | 0.2853 | 28.44% | 0.2392 | 0.2372 | 760.91 | 62.28 | 2345.87 |
| B | frozen | 2 | 0.1006 | 14.68% | 0.0406 | 0.0437 | 12.05 | 0.08 | 723.91 |
| B | partial | 5 | 0.2365 | 31.19% | 0.2893 | 0.2901 | 458.14 | 57.22 | 1132.09 |
| B | full | 5 | 0.2971 | 38.53% | 0.3408 | 0.3440 | 829.20 | 60.48 | 2168.52 |

Partial and full fine-tuning outperform the frozen neural head on both test protocols in this single-seed experiment; full outperforms partial on both. Neither exceeds historical frozen MiniLM-LR in macro-F1. Guardian B full ties its historical MiniLM-LR accuracy (42/109) but has lower macro-F1 (0.3408 versus 0.3667). Historical stylometry remains strongest for A and B.

Full-model selected-checkpoint training macro-F1 is 0.6924 (A) / 0.8242 (B), versus validation 0.2853 / 0.2971: substantial generalization gaps consistent with overfitting under this setup. Both B adaptation test scores exceed their validation scores, so the direction of validation/test differences is not uniform. These observations do not isolate topic effects or establish a universal conclusion about fine-tuning.

All frozen parameters in frozen/partial runs match their initial hashes exactly. Full mode has no frozen parameters; all checkpoints are finite and their hashes match the pre-test lock. All heads use the common initialization SHA recorded in selection_lock.json. The approved Phase 2C implementation files remain byte-identical.

Preservation audit: 810 historical files, 264 protected Phase 2B files, 282 Phase 2C files, all 350 files at the Phase 2D.1 checkpoint and 1,270 ignored Reuters cache files are unchanged. No Reuters neural run exists. Raw bodies and neural checkpoint binaries remain excluded from Git. New phase files remain uncommitted for review on experiments/guardian-neural; no push was performed.

A temporary approval-review usage-limit failure prevented one metadata command from executing. Review became available again after the continuation request; all remaining metadata, notebook execution and checks completed. This did not interrupt the already-running experiment coordinator, change settings or restart training. There are no unresolved technical blockers.

See results/guardian_neural/completion.json for actual elapsed time, exact file checksums and verification evidence; discussion.md for detailed author errors/gaps; guardian_comparison.csv for the complete twelve-row comparison; run_summary.csv for exact times/memory; epoch_curves_A.png and epoch_curves_B.png for recorded-epoch curves. No final academic deliverables were rebuilt.
