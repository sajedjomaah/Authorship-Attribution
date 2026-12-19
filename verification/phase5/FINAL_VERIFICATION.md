# Phase 5 final verification and cleanup

## Outcome and scientific findings

Approved minimal Guardian correction and matched reevaluation completed. Eight confirmed non-editorial identity suffixes were removed; Catherine Bennett's uncertain activity box was retained with disclosure. Same 284 articles, 13 authors, IDs, assignments, grids, tie rules and seeds. Original benchmark/data/checkpoints/science/presentations remain historical references. Reuters experiments were not repeated. Historical MPNet remains original-data exploratory evidence, outside the corrected main comparison.

Every corrected main Guardian model retains exactly the original 109 test predictions, selected C or selected epoch. Accuracy and macro-F1 are therefore unchanged:

| Model | Guardian A accuracy / macro-F1 | Guardian B accuracy / macro-F1 |
|---|---:|---:|
| TF-IDF + LR | 51.38% / .4718 | 52.29% / .4805 |
| Stylometry + LR | 74.31% / .7292 | 68.81% / .6677 |
| Frozen MiniLM + LR | 33.94% / .3239 | 38.53% / .3667 |
| Frozen MiniLM neural head | 16.51% / .1089 | 14.68% / .0406 |
| Partial MiniLM | 22.94% / .1879 | 31.19% / .2893 |
| Full MiniLM | 28.44% / .2392 | 38.53% / .3408 |

LR C values remain 10, 1 and 10 for TF-IDF, stylometry and MiniLM in both protocols. Neural selected epochs remain A: 3/5/5; B: 2/5/5 for frozen/partial/full. All six corrected neural checkpoints were locked before test evaluation. Matched retraining used the approved source algorithms; no new encoder, seed, hyperparameter grid or experiment was introduced.

Some diagnostic outcomes changed. Stylometric topic accuracy is 32.11% (original 30.28%). Masked Guardian A stylometry accuracy is 70.64% (original 69.72%). Formatting-normalized Guardian A stylometry accuracy is 72.48% (original 73.39%). Three A ablation validation macro-F1 scores and several centered topic outcomes changed; no ablation selected C changed. See `results/guardian_authorid_v1/scientific_original_vs_corrected.csv` for exact differences.

Stylometry remains strongest on Guardian, TF-IDF on Reuters. Frozen MiniLM retains strong linearly accessible topic information. Topic/style dependence remains observational: these results do not prove that any representation identifies pure author style or establish causal topic effects. No main prediction changes on this finite single-seed benchmark does not establish that author metadata can never matter. Zero paired correction differences/intervals are conditional on these identical observed prediction arrays, not a population-wide no-effect guarantee.

## Preservation and verification

- 1,257 protected original tracked files unchanged; all 1,285 protected local hashes unchanged, including 15 original checkpoints. All 1,330 approved tracked versions remain exact in the reference copy and original Git history. Nine current entrypoint/README/demo files were intentionally updated; original versions remain preserved.
- Six separate corrected Guardian checkpoints are under `results/guardian_authorid_v1/neural/`. No original official output was overwritten.
- Clean Python 3.11.4 environment without system-site packages installed successfully from pinned requirements; CPU Torch, Transformers, scikit-learn, Streamlit/Jupyter compatibility and final pip check passed. Existing .venv package/source files were not replaced. UI overlay bytecode cleanup is documented separately.
- Seven original Guardian notebooks (01-06 including 05b) executed in isolation. Prepared pool/manifests, 93 features, C choices, predictions, reports and confusions matched originals.
- Six non-training result views (08,10-14) and current notebook 15 executed. All 16 notebooks were reviewed. Reuters preparation/baseline notebooks 07/09 were deliberately not regenerated/refitted under the no-repeat instruction; their saved inputs/results and fitted-model behavior were checked.
- Original Guardian scientific masking/topic/format/error/bootstrap tables independently replayed and matched. Reuters scientific outputs/learning curves were reused unchanged. Corrected Guardian dependencies were refreshed, including 12 validation-only feature-group omissions. Fifty-one scientific evaluation exports (including reused historical scientific evaluations) independently matched metrics, per-label reports, confusions and disjoint train/test IDs.
- All 15 historical checkpoints loaded with verified labels/parameter counts and reproduced one held-out CPU prediction each. Full saved test metrics/confusions were recalculated. Full Reuters neural inference/training was not repeated.
- All 636 Reuters test predictions per classical method matched using existing fitted objects. No Reuters fitting or new source-preparation experiment was performed.
- Fresh encoder checks covered three original complete MiniLM articles and one original complete MPNet article; differences satisfied atol 2e-6, rtol 2e-5. Historical notebook embedding execution otherwise reused verified caches. Eight corrected MiniLM article embeddings were freshly computed. All 82 NLTK resource hashes matched in original and corrected layouts.
- Final local regression: 60/60 passed. Public view: 61 discovered, 47 passed, 14 explicit skips for intentionally absent article/cache/NLP assets. Original local tests were not weakened. Public-only expectations document output-clearing transformations.
- Historical original-data/source rights concerns remain documented. No new training or publication permission is claimed. Exact/normalized and established near-duplicate checks on the corrected pool found no candidates; the uncertain activity box and possible latent identity/formatting cues remain limitations.

## Current deliverables and demonstration

Current main presentation and PDF: `deliverables/corrected/`; 10 slides. Backup remains separate at 27 slides. Main speech: 424 words; emergency: 321. Target budget 260 seconds (4m20s), strict limit 300 seconds, demo separate. All 37 slide/PDF text matches, bounds, current comparison numbers and corrected topic/format diagnostic values were verified. All 21 rubric subcriteria match the authoritative 100-point rubric: 15/25/20/20/10/10 categories. Student name/ID/university/date placeholders and an actual rehearsal remain human actions; no grade is guaranteed.

Actual Windows launch/fallback scripts, clean-environment HTTP health/restart and real headless Edge live prediction passed. Local live demo checks: 24; saved fallback checks: 54. Public dashboard works without article bodies or large weights: missing live assets are handled, all six configurations return saved predictions, and corrected TF-IDF gives real top-three custom-input scores. Scores are uncalibrated; absent saved scores are never fabricated. The README and current verification guide describe asset requirements and execution limits.

## Comprehensive file audit and safe cleanup

Before snapshot: 62,284 files, 4,419,605,693 bytes. Post-cleanup verification snapshot: 144,915 files, 17,855,786,760 bytes, including .git, environments and independent verification/recovery copies. Verification alone accounts for 12,878,614,561 bytes. New corrected checkpoints and verification environments/copies increase total storage; this is not a claim that cleanup reduced overall project size. Metadata inventory read errors: zero. Snapshot counts precede final Git bookkeeping/report additions.

SHA-256 duplicate detection found 3,422 groups, 5,560 extra identical copies and 129,049,092 duplicate bytes above one copy in the initial complete inventory. Identical files were not assumed unnecessary: checkpoints, dependency assets, frozen results, presentation formats and historical evidence can intentionally repeat. Source/reference review covered code, notebook/doc references and CLI/historical entrypoints. No source module or dependency was removed on static evidence alone.

Safe removal: 1,200 unprotected Python bytecode files with surviving source, including UI dependency-overlay bytecode; 22,252,217 bytes (21.22 MiB) saved. No .venv package/source, scientific artifact, dataset, checkpoint, original presentation or personal preparation was deleted. Redundant publication overlay copies were excluded without deleting original project files or existing remote-base files. Questionable historical assets and large verification copies were retained; future removal of redundant verification workspaces needs a separate reviewed decision and could recover substantial storage. No questionable deletion awaits execution here.

Audit evidence: `directory_inventory_before.csv`, `directory_inventory_after.csv`, `file_categories_before.csv`, `largest_files_before.csv`, `exact_duplicate_groups.csv`, `safe_cleanup_removed.csv`, `source_reference_review.csv`, and private complete before/after inventories. Public exclusions and reasons are recorded in `publication_preparation.json`; the public file tree/inventory are separate.

## Publication preparation

Existing repository: https://github.com/sajedjomaah/Authorship-Attribution . No new GitHub repository was created. The separate local publication branch is `publish/guardian-authorid-v1`, based on existing `origin/main` ff948842840d9911ee1a972137e8fabce6df44f9. The private verification branch must not be pushed because its history contains preparation materials.

Public-tree snapshot: 2,068 files, 49,406,650 bytes. Main presentation/PDF included; backup, speeches, Q&A and private builder sources excluded. Article bodies, original source directories, large weights, caches, environments and temporary/QA material excluded. Small trusted fitted LR objects support appropriate live custom-input paths. Executed notebook outputs remain local; public copies are cleared. Main PPT notes contain no private speech. One absolute local interpreter/user path was replaced by placeholders only in public environment metadata; originals are preserved and the transformation is recorded.

Existing remote history (211 blobs) and the candidate tree were screened. No credential-pattern or substantial article-prefix matches were found; no private speech or private absolute paths remain in the candidate. Pattern checks cannot guarantee every possible partial excerpt/secret or resolve rights. No existing remote-history rewrite/removal occurred. Public branch/commit details and final working-tree status are recorded separately after local commits.

## Timing and remaining limitations

Approved execution record starts 2026-12-19T13:09:21.002345+00:00. Report snapshot is 2026-12-19T15:59:27.385764+00:00; recorded wall elapsed 170.1 minutes, including the interval between messages. Matched six-neural-run coordinator: 3380.6 seconds (56m21s). Stage 0/1 plus classical reevaluation: 88.0 seconds. Individual measured training/testing actions are in `neural_summary/run_summary.csv`; runtime is hardware/contention dependent and is not a controlled correction-speed comparison.

Remaining limitations: small/imbalanced data; only 97 Guardian training articles; different A/B test articles; author/topic/corpus confounding; limited seeds and training budget; frozen chunk-pooled representations; imperfect masking; repeated test inspection/exploratory MPNet; retained uncertain identity cue; usage-rights uncertainty. Public live Transformer/held-out reproduction requires separately available local assets. Student identity/rehearsal and explicit future publication approval remain. No ZIP was created, nothing was pushed, and nothing was submitted.

Optional consolidation candidates (retained, not approved for deletion): three independent historical/result/scientific verification copies total 6,050,257,088 bytes. Per-path size, references, protection/recovery context, risk and action are in `cleanup_recommendations.csv`. This potential saving is not included in actual cleanup savings.
