# Corrected Guardian impact assessment: approval proposal

Status: data-only candidate prepared. No corrected-data model inference, fitting, checkpoint selection or replacement of official results has been executed. All analyses proposed below are exploratory after inspection of the historical test results.

## Stage 0: freeze policy and establish replay fidelity

Resolve the retained Catherine Bennett activity-box ambiguity before viewing model effects. The conservative proposal is to retain it and disclose the uncertainty. Alternatively approve only narrowly specified attribution-label removal in a new version before scoring. Freeze the chosen pool, source hashes, manifests and configuration. Verify recovered original fitted objects against saved original predictions. Guardian TF-IDF fitted objects were not exported; reconstruct selected original pipelines from unchanged original training inputs before claiming faithful fixed-model sensitivity.

## Stage 1: inference-only sensitivity

Use original fitted models and all six Guardian neural checkpoints on original and corrected versions of the affected articles. Compare author predictions, top-three candidate rankings, raw decision/logit scores and margins; these scores are not calibrated probabilities unless the original estimator supplies probabilities. Report train, validation and test cases separately; training examples are descriptive in-sample checks. Compare all 93 raw stylometric measurements, fixed-original-vocabulary TF-IDF vectors (including vector norms and out-of-vocabulary changes), and frozen document embedding cosine/L2 distances and chunk counts. Re-encode only changed articles, with text-hash and full encoder/configuration cache keys. Unchanged raw features and frozen embeddings can be reused for 276 articles after hash verification.

This stage measures fixed-model input sensitivity only. It cannot establish the complete effect of contamination in training, validation-based hyperparameter selection, early stopping or checkpoint selection. Neither a small effect nor no prediction flips would certify a corrected benchmark.

## Stage 2: minimum corrected main benchmark

| Experiment | A: four training articles changed | B: no training articles changed, one validation article changed |
|---|---|---|
| TF-IDF + LR | Refit training vocabulary/IDF and all original C candidates; select on corrected validation | Reuse original training vocabulary/IDF and selected C=10. Reconstruct the selected original pipeline because the fitted object is missing; no new C search is required by the certified margin bound |
| Stylometry + LR | Refit scaler and original C candidates on corrected training features | Reuse verified original training features/scaler; evaluate all original C candidates on corrected validation, reconstruct missing candidate fits on unchanged training data |
| Frozen MiniLM + LR | Reuse unchanged raw embeddings; re-encode edited articles; refit training scaler and original C grid | Reuse original training embeddings/scaler; re-evaluate all C candidates on corrected validation and reconstruct missing candidates if needed |
| Frozen neural head | Replay training and validation selection | Recover/replay epoch candidates and corrected-validation early stopping |
| Partial fine-tuning | Replay training and validation selection | Recover/replay epoch candidates and corrected-validation early stopping |
| Full fine-tuning | Replay training and validation selection | Recover/replay epoch candidates and corrected-validation early stopping |

Only winning neural checkpoint weights, epoch and validation macro-F1 were saved, not every epoch's weights or resumable optimizer/RNG states. The scalar training histories cannot certify a corrected-validation winner. Thus six Guardian runs are currently necessary to establish a complete corrected six-model benchmark. B's underlying training trajectory can be reused in principle, but the necessary epoch states are unavailable. Its frozen run originally stopped after four epochs; corrected validation might require the fifth. The selected B checkpoint may ultimately be reusable if replay establishes the same winner and fidelity. This is not a proposal to repeat all 15 neural runs.

Preserve original seeds, configurations, candidate C values [0.1,1,10], tie-breaking and training-only preprocessing. See reevaluation_proposal.json for source configuration hashes. Select using corrected validation only; lock every choice before corrected test evaluation. Do not refit on train+validation. Export all 109 test predictions per selected model, not just edited rows. Save under a new results/guardian_authorid_v1 namespace; never overwrite historical results.

### B TF-IDF selection certificate

The original C=10 validation macro-F1 exceeds its closest competitor by 0.24032253. Only one validation text changes. With 13 classes and minimum validation support 3, one prediction change alters macro-F1 by at most 1/13 for any fixed classifier; the gap can therefore shrink by at most 2/13=0.15384615. The winner remains unique. See B_tfidf_selection_stability.json. This certificate relies on the strict eight-record correction, fixed original training data and verified faithful pipeline reconstruction. It does not bound test accuracy or certify other models' selection.

## Stage 3: dependent Guardian scientific analyses

| Analysis | Necessary action and reuse |
|---|---|
| Content masking | Apply correction before the unchanged masking procedure; recompute eight affected inputs/features/embeddings and repeat or recover A/B masked LR selection. Compare corrected masked against corrected unmasked baselines |
| 83-feature structural control | Re-evaluate A/B control selection. Its within-article masking invariance does not imply invariance to suffix removal, which changes lengths and denominators |
| Feature ablations | Repeat/recover all six existing group omissions for both Guardian protocols using validation only; recompute A training variance/length residualization. Verified unchanged B training transforms may be reused |
| Topic prediction | Repeat three main and three author-centered Guardian probes: four A training articles changed. Refit training SVD/centering/scaling and original C choices. Retain the SVD/centering confound caveat; unchanged dummy class counts may be reused |
| Formatting sensitivity | Apply suffix correction before original formatting normalization; recompute affected derivatives and recover/repeat original selections. Reuse verified unchanged 276 derivatives |
| Error analysis | Regenerate per-author reports, confusion pairs, coefficients and cases from corrected predictions; preserve deterministic case-selection rules and denominators |
| Statistical uncertainty | Recompute Guardian confidence intervals and comparisons with original bootstrap settings (10,000 draws; seeds 2027/2028 as applicable). Original-versus-corrected comparisons can be paired within the same protocol; A and B have different test articles and must not be paired |
| Historical MPNet | Not required if clearly retained as an original-data exploratory historical result. To make a corrected MPNet claim, additionally re-encode eight changed articles and repeat/recover both LR selections; keep original result intact |

All Reuters data, experiments, nine neural checkpoints, learning curves, uncertainty estimates and analyses can be reused unchanged. No Reuters repetition is justified by this Guardian-only issue. Original datasets, manifests, model weights, scientific artifacts and presentation materials remain historical references. Reuse frozen pretrained encoder weights, labels, IDs, seeds, splits and unchanged raw feature/embedding caches after hash checks. Do not reuse adapted-encoder embeddings after weights change, nor transformed features/predictions after the fitted transform changes.

## CPU computational estimate

These are planning estimates, not measured corrected-data runtimes. Historical CPU four-thread run_summary.csv records approximately 42.4 minutes of six Guardian training actions plus 8.75 minutes of testing; cached frozen-head actions exclude initial encoder inference. Historical 284-document frozen MiniLM inference took 180.7 seconds. Re-encoding eight raw and up to eight masked/eight formatting variants is much smaller, subject to model initialization and chunk counts.

| Work | Estimated CPU time | Basis |
|---|---:|---|
| Stage 0/1 recovery and fixed-model sensitivity | 2-5 minutes | Eight changed documents; model loading and original selected TF-IDF reconstruction |
| Main classical LR selection and feature/embedding updates | 0.5-2 minutes | Small training matrices; at most original three C candidates per model/protocol before reuse |
| Two frozen neural-head replays | 0.5-2 minutes | Historical combined training actions 29 seconds; allow extra epoch/export overhead |
| Two partial fine-tuning replays | 12-20 minutes | Historical combined training 15.4 minutes |
| Two full fine-tuning replays | 22-35 minutes | Historical combined training 26.5 minutes |
| Six neural final tests and exports | 6-12 minutes | Historical combined test actions 8.75 minutes |
| Guardian dependent analyses and uncertainty | 3-10 minutes | Small LR fits, limited changed-document inference, bootstrap/report generation |
| Optional corrected historical MPNet | 2-8 minutes additional | Engineering estimate, no usable persisted MPNet timing |

Budget approximately 50-85 minutes for the full corrected main benchmark and dependent Guardian science, excluding optional MPNet and human review. Stopping changes, hardware contention, cache availability and replay-fidelity problems can change this range. Stage 1 alone is the recommended first execution approval; it does not authorize a corrected-benchmark claim.

## Presentation and scientific consequences

Keep original benchmark tables explicitly labelled original-data historical results. Do not claim the observed scores were inflated, the cues were exploited or model rankings change before measurement. Corrections could alter validation winners, neural checkpoints, feature coefficients, per-author errors and uncertainty. After approved reevaluation, update the primary result comparison, discussion, slides and demonstration in a versioned manner; retain the original artifacts. A/B differences remain observational: topics, articles and authorship signals are confounded. The eight-record correction is not proof of an author-metadata-free corpus, particularly while the activity box remains uncertain. Dataset-usage uncertainty remains as already documented.

After approved correction and necessary reevaluation, resume remaining Phase 5 verification, cleanup and publication preparation. No ZIP or GitHub push is authorized here.
