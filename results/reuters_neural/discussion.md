# Reuters neural results: three fixed training seeds



## Observed individual runs



- frozen, seed 42: selected epoch 4/5; validation macro-F1 0.7389; test accuracy 75.00%, macro-F1 0.7226, weighted-F1 0.7232; 477/636 correct.

- frozen, seed 43: selected epoch 5/5; validation macro-F1 0.7588; test accuracy 77.04%, macro-F1 0.7491, weighted-F1 0.7498; 490/636 correct.

- frozen, seed 44: selected epoch 3/5; validation macro-F1 0.7381; test accuracy 76.10%, macro-F1 0.7351, weighted-F1 0.7353; 484/636 correct.

- full, seed 42: selected epoch 4/5; validation macro-F1 0.7533; test accuracy 76.10%, macro-F1 0.7368, weighted-F1 0.7376; 484/636 correct.

- full, seed 43: selected epoch 5/5; validation macro-F1 0.7567; test accuracy 76.42%, macro-F1 0.7328, weighted-F1 0.7338; 486/636 correct.

- full, seed 44: selected epoch 4/5; validation macro-F1 0.7688; test accuracy 74.53%, macro-F1 0.7018, weighted-F1 0.7029; 474/636 correct.

- partial, seed 42: selected epoch 5/5; validation macro-F1 0.7520; test accuracy 73.90%, macro-F1 0.6928, weighted-F1 0.6939; 470/636 correct.

- partial, seed 43: selected epoch 5/5; validation macro-F1 0.7775; test accuracy 76.73%, macro-F1 0.7346, weighted-F1 0.7356; 488/636 correct.

- partial, seed 44: selected epoch 5/5; validation macro-F1 0.7576; test accuracy 75.16%, macro-F1 0.7098, weighted-F1 0.7110; 478/636 correct.



## Mean and sample standard deviation (ddof=1)



- frozen: accuracy 76.05% +/- 1.02%; macro-F1 0.7356 +/- 0.0132; weighted-F1 0.7361 +/- 0.0133. Macro-F1 range 0.7226-0.7491; mean selected epoch 4.00; mean training action 16.2s.

- full: accuracy 75.68% +/- 1.01%; macro-F1 0.7238 +/- 0.0192; weighted-F1 0.7248 +/- 0.0190. Macro-F1 range 0.7018-0.7368; mean selected epoch 4.33; mean training action 1745.9s.

- partial: accuracy 75.26% +/- 1.42%; macro-F1 0.7124 +/- 0.0210; weighted-F1 0.7135 +/- 0.0209. Macro-F1 range 0.6928-0.7346; mean selected epoch 5.00; mean training action 847.5s.



## Descriptive comparisons



- partial minus frozen: mean accuracy -0.0079; mean macro-F1 -0.0232.

- full minus frozen: mean accuracy -0.0037; mean macro-F1 -0.0118.

- full minus partial: mean accuracy +0.0042; mean macro-F1 +0.0114.

- partial minus Frozen MiniLM + LR: mean macro-F1 difference -0.0353.

- partial minus TF-IDF + LR: mean macro-F1 difference -0.0868.

- full minus Frozen MiniLM + LR: mean macro-F1 difference -0.0239.

- full minus TF-IDF + LR: mean macro-F1 difference -0.0754.

- frozen: mean train-minus-validation macro-F1 +0.0299; strongest mean author F1 LynnleyBrowning (0.9932), lowest TanEeLyn (0.0973). Largest directed error totals over three seeds: TanEeLyn -> PeterHumphrey: 125; ScottHillis -> JaneMacartney: 50; JaneMacartney -> ScottHillis: 48.

- partial: mean train-minus-validation macro-F1 +0.0171; strongest mean author F1 KarlPenhaul (1.0000), lowest TanEeLyn (0.0755). Largest directed error totals over three seeds: TanEeLyn -> PeterHumphrey: 138; ScottHillis -> MureDickie: 101; JaneMacartney -> MureDickie: 83.

- full: mean train-minus-validation macro-F1 +0.0576; strongest mean author F1 KarlPenhaul (1.0000), lowest TanEeLyn (0.0575). Largest directed error totals over three seeds: TanEeLyn -> PeterHumphrey: 135; ScottHillis -> MureDickie: 96; JaneMacartney -> MureDickie: 66.



## Scientific limits



All three seeds are primary results; no best-seed reporting or selection. Sample SD measures training-seed variability conditional on this fixed split and test set, not uncertainty from finite test sampling. Three seeds provide limited stability evidence, not statistical robustness.

Aggregated confusion totals count repeated predictions across three models: 1,908 predictions on the same 636 articles, not 1,908 independent test articles. Author supports are small; interpret per-author differences descriptively.

Guardian and Reuters differ in authors, topics/beats, editorial context, article distributions, train counts and test composition. Cross-corpus comparisons do not isolate dataset-size effects; accuracy does not prove writing-style recognition.

The fixed neural head uses unstandardized unit embeddings and a bounded AdamW schedule; historical MiniLM-LR uses training-only StandardScaler and validation-selected C with a different optimizer/objective. Differences need not reflect encoder representation quality alone. The Guardian artifact-only diagnostic found no implementation defect and no Guardian run was added.

Selected-checkpoint train/validation gaps describe possible overfitting, not its cause. Online training losses use dropout and changing within-epoch parameters. Per-epoch training macro-F1 was not logged; only selected-checkpoint train F1 is available. No missing trajectory was invented.

Frozen runtimes reuse verified embeddings and exclude original encoder inference. Partial/full modes recompute current-weight document representations with full chunk coverage. All nine selections were locked before any official test evaluation; no settings changed based on test outcomes.

Reuters reuse candidates were conservatively handled but not exhaustively manually adjudicated; unflagged event/reuse dependencies may remain. Existing usage caveats and attribution are retained. No masking, dataset-size learning curve, MPNet or final-deliverable rebuild occurred. Stop for approval before Phase 3 scientific analysis.
