# Phase 6: scientific discussion

Phase 6 is exploratory after prior test inspection. Ablations use training/validation only; no ablation test predictions, full-baseline refit, additional TF-IDF training or additional Transformer training were performed.

Observed validation A: saved full stylometric macro-F1=0.7153. Omit Function words: 0.6018 (delta -0.1136, C=0.1). Omit Punctuation: 0.6352 (delta -0.0801, C=10). Omit Other character/token ratios: 0.6899 (delta -0.0254, C=1). Omit Word length: 0.7175 (delta +0.0021, C=10). Omit Sentence length: 0.7237 (delta +0.0084, C=0.1). Omit Vocabulary richness: 0.7346 (delta +0.0193, C=1).

Largest observed omission loss in A: Function words (-0.1136). This is conditional validation utility under retuned C, not a causal effect or a test-validated ranking.

Observed coefficient evidence A: largest mean absolute standardized coefficients per feature in Sentence length (0.1437), Vocabulary richness (0.1370). Coefficients can reflect correlated measurements and do not prove style-specific mechanisms.

Observed confusion A: most cross-method error votes for hugoyoung / martinkettle: 14 votes on 8 distinct articles across 4 methods. These votes are correlated.

Observed relatively robust authors A: simonhoggart (minimum recall across four methods 0.800, support 5), peterpreston (minimum recall across four methods 0.556, support 9), catherinebennett (minimum recall across four methods 0.500, support 8). This is a descriptive ranking, not an established author property.

Observed authors with TF-IDF recall below 0.5 in A: stylometry improves 5 of 5, leaves 0 unchanged and worsens 0. It corrects 22 of 43 TF-IDF errors and introduces 1 errors on previously correct articles in this subgroup.

Observed tests A: TF-IDF: accuracy=0.5138, macro-F1=0.4718; Stylometry: accuracy=0.7431, macro-F1=0.7292; MiniLM: accuracy=0.3394, macro-F1=0.3239; MPNet: accuracy=0.3211, macro-F1=0.3017.

Observed validation B: saved full stylometric macro-F1=0.6395. Omit Punctuation: 0.5570 (delta -0.0824, C=1). Omit Vocabulary richness: 0.6090 (delta -0.0305, C=0.1). Omit Other character/token ratios: 0.6109 (delta -0.0285, C=0.1). Omit Sentence length: 0.6201 (delta -0.0194, C=0.1). Omit Word length: 0.6617 (delta +0.0223, C=1). Omit Function words: 0.7625 (delta +0.1230, C=1).

Largest observed omission loss in B: Punctuation (-0.0824). This is conditional validation utility under retuned C, not a causal effect or a test-validated ranking.

Observed coefficient evidence B: largest mean absolute standardized coefficients per feature in Vocabulary richness (0.1343), Punctuation (0.1239). Coefficients can reflect correlated measurements and do not prove style-specific mechanisms.

Observed confusion B: most cross-method error votes for hugoyoung / martinkettle: 13 votes on 9 distinct articles across 4 methods. These votes are correlated.

Observed relatively robust authors B: jonathanfreedland (minimum recall across four methods 0.600, support 10), catherinebennett (minimum recall across four methods 0.375, support 8), peterpreston (minimum recall across four methods 0.333, support 9). This is a descriptive ranking, not an established author property.

Observed authors with TF-IDF recall below 0.5 in B: stylometry improves 4 of 5, leaves 1 unchanged and worsens 0. It corrects 20 of 40 TF-IDF errors and introduces 0 errors on previously correct articles in this subgroup.

Observed tests B: TF-IDF: accuracy=0.5229, macro-F1=0.4805; Stylometry: accuracy=0.6881, macro-F1=0.6677; MiniLM: accuracy=0.3853, macro-F1=0.3667; MPNet: accuracy=0.2936, macro-F1=0.2708.

Strict consistency criterion (recall >= 0.5 for every method in both experiments): no author meets it.

Observed TF-IDF B-minus-A: accuracy +0.0092; macro-F1 +0.0087. A/B tests contain different articles, so this is not a paired causal topic effect.

Observed Stylometry B-minus-A: accuracy -0.0550; macro-F1 -0.0615. A/B tests contain different articles, so this is not a paired causal topic effect.

Observed MiniLM B-minus-A: accuracy +0.0459; macro-F1 +0.0429. A/B tests contain different articles, so this is not a paired causal topic effect.

Observed MPNet B-minus-A: accuracy -0.0275; macro-F1 -0.0309. A/B tests contain different articles, so this is not a paired causal topic effect.

Hypotheses: punctuation/function-word measurements may retain author-associated habits, while semantic embeddings may emphasize content, named entities or quotations. Frozen encoders were optimized for sentence similarity rather than authorship. Weighted chunk means discard cross-chunk order and attention; 384/768-dimensional embedding classifiers may overfit just 97 training examples. These potential explanations are not experimentally isolated causes. Editorial practice and formatting can also affect explicit style features. Coefficients and ablations establish predictive associations, not author-specific style.

Limitations: 284 articles, 13 authors and only 97 training/78 validation articles per experiment; unequal author support and test classes as small as three articles; correlated features and unequal group sizes; multiple validation comparisons on one fixed split; length-dependent vocabulary richness and heuristic sentence segmentation; different A/B test articles, shared pools and topic/style confounding; possible quotations, formatting or editorial cues and unknown temporal/pretraining exposure. MPNet was an exploratory follow-up prompted by MiniLM test scores, not preregistered or independent confirmation. No uncertainty interval, statistical-significance or causal topic-dependence claim is made. Existing dataset-usage uncertainty remains documented and unresolved; this analysis establishes no additional rights. Stronger conclusions require a separately designed evaluation rather than further test-driven revisions here.
