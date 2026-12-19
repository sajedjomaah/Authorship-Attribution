# Phase 2D.3: official Reuters neural experiments

Exactly nine approved runs: frozen/partial/full MiniLM at seeds 42,43,44. The three seed-42 runs pass a technical gate before seeds 43/44 proceed. Every run is sequential, with no overwrites or silent retries. All nine checkpoints are locked before the first official test prediction. This phase does not modify Guardian results, train extra Guardian models, tune hyperparameters or start Phase 3.

## Preservation and diagnostic

Preflight: all 45 accepted tests pass; historical and protected baseline/Guardian artifacts match. Phase 2D.2 is committed locally as `9eab491e9eec11ba457ebc9652e8bc2685ecac83`; branch `experiments/reuters-neural`; no push. The preservation snapshot contains 507 tracked files and all six Guardian checkpoint hashes, in addition to earlier historical/cache references.

The existing-artifact Guardian frozen-head diagnostic is in `results/reuters_neural/guardian_diagnostic/`. No implementation defect was found. NumPy logits reproduce saved predictions and cross-entropy; labels, optimizer groups/LR, accumulation and parameter updates are correct. Unit inputs, only 25 updates per epoch, a fixed short schedule, different regularization/optimizer and no StandardScaler distinguish the head from historical MiniLM-LR. Predictions concentrate especially in B, where two authors receive 94.50% of test predictions. These are plausible optimization limitations, not isolated causal explanations. No new Guardian experiment was performed. Per-epoch training macro-F1 was never saved and cannot be reconstructed; selected-checkpoint training F1 and validation trajectories are reported without inventing missing values.

## Fixed protocol and training

Unchanged Reuters13: 503 train,130 validation,636 test. All mappings, hashes, record IDs and original C50 partition assignments are verified by the existing loaders. Author selection and cleaning remain frozen. Conservative reuse handling did not exhaustively manually adjudicate all lexical-similarity candidates; residual unflagged dependence remains possible.

Pinned `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; identical Linear(384,13) heads matched within each seed, fresh pinned initialization across runs. Total parameters 22,570,381; trainable frozen/partial/full 5,005 / 3,553,933 / 22,570,381. Partial trains only blocks 5-6 and the head. Frozen modules remain in eval mode.

Full article coverage, nonoverlapping 254-content-token chunks plus two special tokens, padding-masked mean including special tokens, chunk L2, content-token-weighted aggregation, document L2. One loss/prediction per article. Adapted modes retain gradients through every chunk and use current weights. Frozen mode reuses the verified Phase 2D.1 cache, checked against pool/manifest hashes, stable IDs, text hashes, model/tokenizer artifacts, encoder configuration, matrix SHA and unit norms. No scaling is added to neural inputs.

Unchanged Phase 2C optimizer/loop: AdamW, encoder LR 2e-5, head LR 1e-3, weight decay .01, maximum five epochs, patience two, CPU FP32/four threads, one-document microbatch, accumulation four. 503 documents give 126 updates per epoch; the last group of three divides each loss by three. Select validation macro-F1 only, earlier epoch on ties, restore the selected checkpoint. Test information never revises settings. Post-selection training-set metrics are diagnostic only.

## Implementation and outputs

- `src/reuters_neural.py`: read-only verified cache adapter; old Phase 2C model/training modules are unchanged.
- `scripts/run_reuters_neural.py`: fixed staged matrix, technical checks, checkpoint lock, sequential child processes and actual-worker RSS/peak monitoring. No arguments is plan-only; --execute runs the approved phase. Failures stop, preserving logs/partial artifacts.
- `scripts/finish_reuters_neural.py`: independent exported-metric verification, individual/multi-seed summaries, per-author errors, complete comparisons, figures, notebook execution, full tests and historical/frozen-checkpoint/token-coverage audit.
- `notebooks/11_reuters_neural_results.ipynb`: executed analysis without training.
- `results/minilm_finetuning/reuters/official/{mode}/seed_{seed}/`: configs, model/data provenance, losses/validation history, selected checkpoint/SHA, diagnostics, official predictions/metrics/reports/confusion CSV+PNG, frozen-parameter checks.
- `results/reuters_neural/`: Guardian diagnostic; seed-42 gate; all-nine lock; individual and mean/sample-SD/min/max scores; selected epoch/runtime means; complete Reuters and Guardian/Reuters tables; gaps; author statistics/confusions; curves; process logs/memory; regression logs; completion audit.

Checkpoints remain local-only under the existing *.pt ignore rule. Raw/cleaned text and old embedding caches remain ignored. No article body is printed or added to outputs. Run configurations and all previous results are never overwritten.

## Interpretation requirements

Report every seed and use means/sample SD (ddof=1) as primary neural results. Three training seeds on one split measure training variation, not finite-test uncertainty or broad statistical robustness. Aggregated confusions sum predictions on the same 636 articles; 1,908 predictions do not represent 1,908 independent articles. Historical single-seed baselines have no estimated training-seed SD; leave entries missing, not falsely zero.

The complete comparison includes Reuters majority, TF-IDF-LR, stylometry-LR, frozen MiniLM-LR and three neural modes. Combined tables preserve Guardian A/B single-seed results separately from Reuters three-seed means. Different corpora, authors, beats, editorial contexts, sample counts and test sets do not isolate dataset-size effects. Attribution accuracy is not proof of writing-style recognition. Frozen caching changes runtime accounting; document the omitted original inference cost. No masking, size learning curves, extra encoders, MPNet, final-report rebuild or GitHub push.

Actual outcomes and verification evidence will be saved by the automatic analysis in discussion.md, run_summary.csv, seed_statistics.csv, reuters_comparison.csv, guardian_reuters_comparison.csv and completion.json. Stop after all nine runs; wait for approval before Phase 3 scientific analysis.
