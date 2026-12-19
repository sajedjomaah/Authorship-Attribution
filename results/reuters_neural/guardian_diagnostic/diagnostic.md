# Guardian frozen-head diagnostic (existing artifacts only)

No implementation defect found. No additional official Guardian run, optimizer update, encoder inference or hyperparameter change was performed.

Sorted 13-author mappings match historical LR classes. Independent NumPy logits from saved head tensors and verified cached vectors reproduce validation/test predictions exactly; cross-entropy matches the saved selected-training loss. The head receives gradients outside the frozen encoder context. Existing tests verify gradients, updates, groups and accumulation. AdamW contains exactly head weight/bias in frozen mode, LR 1e-3, weight decay 0.01; encoder LR 2e-5 is not mistakenly applied to the head. Each 97-document epoch has 25 updates, including the correctly averaged singleton final group. A completed 125 updates but selected epoch 3 (75 updates); B completed 100 and selected epoch 2 (50 updates).

Raw input vectors have L2 norm 1. Historical LR fits StandardScaler on training only, transforming coordinate scales substantially, then uses validation-selected C and lbfgs (max_iter 2000). The neural head uses unstandardized unit vectors, fixed AdamW, five epochs at most, no LR search, and a different regularization formulation. Solver, conditioning, step budget and objective differences can contribute; they are not isolated causal explanations.

Losses decline modestly and remain near log(13)=2.565 at early stages. A validation macro-F1 peaks at 0.1502 (epoch 3); B at 0.1006 (epoch 2), although later cross-entropy still decreases. Selected-checkpoint training macro-F1 is only 0.2738 / 0.1658. This is consistent with limited optimization/discrimination under the fixed budget, not proof that the representation cannot identify authors.

Predictions concentrate: A selects 8 of 13 authors on validation/test, with top-two shares 71.79% / 65.14%; B selects 5 validation and 4 test authors, with top-two shares 85.90% / 94.50%. These are descriptive collapse-like tendencies, not complete one-class collapse. The exact distributions and true counts are in class_distributions.csv.

Per-epoch training macro-F1 was not recorded in Phase 2C histories, and intermediate head states were not retained. Its trajectory cannot be reconstructed from existing artifacts. The review therefore reports per-epoch validation macro-F1 and only selected-checkpoint training macro-F1, without inventing missing values. This logging limitation is not an identified optimization defect.

Proceed with the original approved Reuters settings; preserve optimization limitations for later Phase 3 analysis. No additional Guardian experiments or configuration changes are authorized here.
