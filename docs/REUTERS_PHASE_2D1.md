# Phase 2D.1: official Reuters Logistic Regression baselines

This phase evaluates three feature representations on the existing Reuters13 manifest: TF-IDF, 93 stylometric features, and frozen MiniLM document embeddings. No neural classification head or encoder fine-tuning is run. The 15 neural runs remain pending.

## Fixed data and preservation

13 authors; 503 training / 130 validation / 636 test articles, total 1,269. The existing manifest SHA-256 is `04b0b20ecaf0fbb7f97857401c9f5a7e4d8e20549f22ddedfb28cfb54d41c386`; article pool SHA-256 is `640467c8dfe068ecbc6399ab20588b01042c29c8f14335e58bb516d89c8c5095`.

Loading reuses `src.minilm_experiments.load_protocol` and `src.experiment_data` to check prepared artifact hashes, one-to-one joins, all article text hashes, exact author mappings, unique records, author coverage, original partitions and split counts. All development records originate in C50train and all final-test records in C50test. No cleaning, author selection, text or split is changed.

The 391 reuse pairs comprise 20 confirmed normalized repeats and 371 other lexical-reuse risks. Candidate identities were not exhaustively manually adjudicated. Conservative handling removed all retained flagged pairs, but cannot rule out unflagged reuse, common-event dependence or paraphrases. See the unchanged preparation audit for the decision ledger and per-author counts.

The 39 preflight tests passed; all 810 historical hashes and 264 protected Phase 2B files matched. Phase 2C was preserved in local commit `3d18238caaf435405baee35cc9321bec8894b893` before switching to `experiments/reuters-official-baselines`. All pre-existing tracked files are protected by an additional snapshot. No push is performed.

## Matched historical methodology

All models use the historical Logistic Regression configuration: solver lbfgs, max_iter 2000, tolerance 1e-4, random_state 42; candidate C values 0.1, 1, 10. Convergence warnings cause failure rather than being ignored. Models fit only the 503 training articles; selected models are not refitted on training plus validation.

- **TF-IDF:** lowercased word unigrams, sklearn default tokenizer/token pattern, minimum document frequency 2, maximum document frequency 1.0, no stopword list, sublinear TF, smoothed IDF, L2 normalization. Vocabulary and IDF fit training only. Independent training-document-frequency checks verify the IDF values. Rank candidates by validation macro-F1, then accuracy, then smaller C. Save vectorizer.joblib and classifier.joblib.
- **Stylometry:** reuse the exact historical 93 features and their ordered definitions, verifying dimensions and finite values. No metadata features. StandardScaler fits training only; save the scaler/classifier together in classifier.joblib. Rank candidates by validation macro-F1, then accuracy, then smaller C.
- **Frozen MiniLM:** pinned `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`; CPU FP32, four threads. Verify the full historical model/tokenizer artifact hashes. Reuse unchanged `src.transformer_embeddings` for complete, nonoverlapping 254-content-token chunks plus two special tokens. Mask padding from mean pooling, include special tokens, L2-normalize chunks, aggregate by content-token count, then L2-normalize the 384-dimensional document vector. All parameters are frozen; eval/inference mode only; encoder tensor hashes checked before/after. StandardScaler and Logistic Regression fit training only. Preserve the historical embedding tie-break: validation macro-F1, then smaller C (no accuracy tie-break).

Frozen inference on all splits fits no data-dependent parameters or labels. Cache identities include stable article ID, clean text SHA-256 and encoder/preprocessing configuration. Cache diagnostics expose token/chunk counts and per-document provenance without article bodies. The aggregate local cache uses IDs and vectors in manifest split order. Downloaded weights are unchanged.

## Selection and official test evaluation

All three selections, scores and serialized model hashes are frozen in `selection_lock.json` **before the first test prediction**. Every model is evaluated once on the 636 test records. Reports retain all 13 candidate authors and zero_division=0. Metrics include accuracy, macro-F1, weighted-F1, macro precision/recall and correct count. Export article-level predictions, classification and per-author reports, confusion CSV and PNG.

A deterministic most-frequent DummyClassifier fits training labels only. It provides context and is not used for hyperparameter selection. Its chosen majority class is recorded in its configuration.

An independent verifier recalculates metrics, per-author values, confusion totals/diagonals and ID alignment from saved predictions. Reloaded serialized objects must reproduce predictions; scaled models additionally verify training means, variances and sample count. These checks do not change settings or retrain a model.

## Files and reproduction

- `notebooks/09_reuters_baselines.ipynb`: executed scientific narrative, shared-function calls, validation and test tables, consistency checks and interpretation.
- `src/reuters_baselines.py`: Reuters orchestration reusing the shared historical classification, stylometry, embedding/cache and loading functions.
- `tests/test_reuters_baselines.py`: focused synthetic checks for selection/test isolation, complete immutable selection locks and corruption detection.
- `results/reuters_baselines/{tfidf,stylometry,minilm,dummy}/`: fitted objects, model-specific configurations, metadata, scores and official evaluation exports.
- Top-level result files: immutable selection lock, test summary, Guardian/Reuters comparison, per-author comparison, directed confusions, runtime table, figure, discussion and verification metadata.

Run once in the repaired environment:
```powershell
.venv_reuters\Scripts\python.exe -B scripts/execute_dataset_notebook.py notebooks/09_reuters_baselines.ipynb
```
The notebook uses saved-artifact review/resume mode when a selection lock exists; it does not retrain or overwrite official predictions. It has already executed all nine code cells. Fitted scaled pipelines contain both preprocessing and classifier. Local per-article and aggregate embedding caches are ignored by Git. Raw/cleaned bodies remain excluded. Numeric feature tables, metadata, fitted objects and reports contain no full article text.

## Scientific interpretation

See `results/reuters_baselines/discussion.md` and `guardian_reuters_comparison.csv` for actual findings. The main comparison has nine rows: three representations each for Guardian A, Guardian B and Reuters. MPNet results are preserved but excluded from the main table.

Corpus differences include authors, topics/beats, editorial conventions, publication contexts, sample counts and test composition. Performance differences do not isolate training-set size, establish causal topic dependence, or prove recognition of author-specific style. Frozen embeddings may emphasize semantic information, and chunk pooling may attenuate structure; these are hypotheses rather than demonstrated causes. Existing Guardian dataset-usage caveats remain documented; Reuters source attribution and modification notices remain in `docs/REUTERS_PHASE_2B.md`.

Stop after these baselines. Guardian neural training in Phase 2D.2 requires approval.

## Actual results

| Representation | Selected C | Validation macro-F1 | Test accuracy | Test macro-F1 | Test weighted-F1 | Correct |
|---|---:|---:|---:|---:|---:|---:|
| tfidf | 10 | 0.8347 | 80.35% | 0.7992 | 0.8007 | 511/636 |
| stylometry | 1 | 0.5864 | 50.63% | 0.5155 | 0.5164 | 322/636 |
| minilm | 10 | 0.8220 | 74.69% | 0.7477 | 0.7495 | 475/636 |

Majority context: 50/636 correct (7.86% accuracy), macro-F1 0.0112. The training-majority class is MatthewBunce.

Measured feature/selection/evaluation totals: TF-IDF 2.10 seconds (recovery timing caveat below), stylometry 3.70 seconds, frozen MiniLM 214.46 seconds including 213.51 seconds for verified embedding generation.

## Observed per-author differences and confusions

- tfidf: highest per-author F1 KarlPenhaul (0.9901); lowest ScottHillis (0.4124). Largest directed confusions: JaneMacartney -> ScottHillis: 21; PeterHumphrey -> TanEeLyn: 16; ScottHillis -> JaneMacartney: 15.
- stylometry: highest per-author F1 MatthewBunce (0.7963); lowest ScottHillis (0.1649). Largest directed confusions: TanEeLyn -> PeterHumphrey: 14; MureDickie -> ScottHillis: 12; ScottHillis -> MureDickie: 12.
- minilm: highest per-author F1 KarlPenhaul (1.0000); lowest ScottHillis (0.3019). Largest directed confusions: JaneMacartney -> ScottHillis: 24; PeterHumphrey -> TanEeLyn: 18; ScottHillis -> JaneMacartney: 18.

## Observed Guardian/Reuters comparison

TF-IDF test accuracy rises from 51.38% (Guardian A) / 52.29% (Guardian B) to 80.35% (Reuters). Frozen MiniLM rises from 33.94% / 38.53% to 74.69%. Stylometry falls from 74.31% / 68.81% to 50.63%. The ranking changes: stylometry leads on the two Guardian protocols, whereas TF-IDF leads on Reuters and frozen MiniLM is second. These are cross-corpus observations, not controlled estimates of the effect of training size or proof of style recognition.

## Execution recovery and timing limitation

The initial execution failed while Matplotlib tried to enable a GUI backend in the lightweight IPython runner. All three validation selections and fitted models were already saved. Recovery selected Agg, reloaded the original fitted objects and embedding cache, and reused existing TF-IDF test predictions. No baseline was retrained and no settings changed. The final notebook executed all nine code cells. Original feature/selection timings are retained; TF-IDF final evaluation timing measures recovery plotting/metric export and excludes the first prediction/failed plotting attempt. See recovery.json for source hashes and details.

## Final verification and repository state

All 43 tests pass (39 existing plus four focused tests), with no failures/skips; pip check passes. All 810 historical files, 264 protected Phase 2B files and 282 files from the Phase 2C checkpoint remain unchanged. Independently verified all 1,269 embedding cache identities, document hashes, token counts/full chunk coverage and aggregate vectors. All official predictions, metrics, confusion matrices and 13-author reports agree. All nine notebook code cells have saved outputs and no errors.

Phase 2C commit: `3d18238caaf435405baee35cc9321bec8894b893`. Current branch: `experiments/reuters-official-baselines`. Phase 2D.1 files remain uncommitted for review. Main and GitHub are unchanged. There are no unresolved technical blockers; the plotting issue is resolved. No official neural run has started. Actual elapsed time is recorded in `results/reuters_baselines/completion.json`.
