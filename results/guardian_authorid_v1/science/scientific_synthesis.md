# Current corrected Guardian benchmark and unchanged Reuters evidence

# Scientific synthesis: style, content and authorship



## Verified observations



Official results remain unchanged. Stylometry leads on Guardian A/B (macro-F1 0.7292/0.6677); TF-IDF leads on Reuters (0.7992). Reuters frozen/partial/full neural mean macro-F1 is 0.7356/0.7124/0.7238. Fine-tuning helped relative to the weak Guardian frozen head, but did not improve the Reuters three-seed mean. This does not isolate a corpus-size effect.

- guardian_A, minilm: original/masked macro-F1 0.3239/0.6660; difference +0.3421.

- guardian_A, stylometry: original/masked macro-F1 0.7292/0.7019; difference -0.0273.

- guardian_A, tfidf: original/masked macro-F1 0.4718/0.3946; difference -0.0772.

- guardian_B, minilm: original/masked macro-F1 0.3667/0.4815; difference +0.1148.

- guardian_B, stylometry: original/masked macro-F1 0.6677/0.6611; difference -0.0066.

- guardian_B, tfidf: original/masked macro-F1 0.4805/0.3837; difference -0.0968.

- reuters, minilm: original/masked macro-F1 0.7477/0.5570; difference -0.1907.

- reuters, stylometry: original/masked macro-F1 0.5155/0.5580; difference +0.0425.

- reuters, tfidf: original/masked macro-F1 0.7992/0.5677; difference -0.2315.

Masked MiniLM improves on both Guardian protocols but declines on Reuters. This is an observed corpus-dependent response, not proof that masking isolates style or that semantic content alone caused the original scores.



## Masking and measurement caveats



The matched 83-feature structural negative control is invariant by construction. The raw 93-feature model additionally changes word lengths, richness, capitalization proportions and character denominators after placeholder insertion. Its performance shift cannot be interpreted solely as content removal. POS masking also removes genuine lexical style, leaves numbers/function-word homographs and introduces synthetic/OOD patterns; it is not a perfect topic/style intervention.

- guardian_A: training word_chars_mean mean 4.7094 -> 6.0491 after placeholders.

- guardian_A: training type_token_ratio mean 0.4950 -> 0.1007 after placeholders.

- guardian_B: training word_chars_mean mean 4.7133 -> 6.0990 after placeholders.

- guardian_B: training type_token_ratio mean 0.4972 -> 0.1018 after placeholders.

- reuters: training word_chars_mean mean 4.9247 -> 6.6525 after placeholders.

- reuters: training type_token_ratio mean 0.5291 -> 0.1335 after placeholders.



## Within-Reuters learning curves



- minilm: smallest subset 119 articles, mean macro-F1 0.7428 (subset-composition SD 0.0216); full 503-article reused result 0.7477; endpoint change +0.0049. Full results are one reused measurement, not three independent replications.

- stylometry: smallest subset 119 articles, mean macro-F1 0.4456 (subset-composition SD 0.0184); full 503-article reused result 0.5155; endpoint change +0.0698. Full results are one reused measurement, not three independent replications.

- tfidf: smallest subset 119 articles, mean macro-F1 0.7516 (subset-composition SD 0.0144); full 503-article reused result 0.7992; endpoint change +0.0476. Full results are one reused measurement, not three independent replications.

- minilm, 119 training articles: test macro-F1 mean 0.7428; subset SD 0.0216; measurements 3.

- minilm, 249 training articles: test macro-F1 mean 0.7542; subset SD 0.0152; measurements 3.

- minilm, 373 training articles: test macro-F1 mean 0.7516; subset SD 0.0169; measurements 3.

- minilm, 503 training articles: test macro-F1 mean 0.7477; subset SD not estimated (one reused full result); measurements 1.

- stylometry, 119 training articles: test macro-F1 mean 0.4456; subset SD 0.0184; measurements 3.

- stylometry, 249 training articles: test macro-F1 mean 0.4973; subset SD 0.0188; measurements 3.

- stylometry, 373 training articles: test macro-F1 mean 0.5187; subset SD 0.0138; measurements 3.

- stylometry, 503 training articles: test macro-F1 mean 0.5155; subset SD not estimated (one reused full result); measurements 1.

- tfidf, 119 training articles: test macro-F1 mean 0.7516; subset SD 0.0144; measurements 3.

- tfidf, 249 training articles: test macro-F1 mean 0.7812; subset SD 0.0106; measurements 3.

- tfidf, 373 training articles: test macro-F1 mean 0.8125; subset SD 0.0149; measurements 3.

- tfidf, 503 training articles: test macro-F1 mean 0.7992; subset SD not estimated (one reused full result); measurements 1.

The observed curves are not monotonically increasing: 75% subset means can exceed the one full-data result. TF-IDF and stylometry improve from the smallest to full sets, but MiniLM changes little. Fixed-validation selection noise and subset composition remain plausible explanations, not demonstrated causes.



## Stylometric separation and ablations



Training-only per-feature/group variance and length-residualized measurements are descriptive. Different author populations, sample counts, encoding/editorial conventions and length distributions remain confounded. Raw eta-squared is upward-biased by small per-author samples (97 Guardian versus 503 Reuters training articles); length residualization does not remove that bias. Do not attribute a cross-corpus difference solely to editorial standardization.

- guardian_A, log-length adjusted=False: mean group eta-squared 0.4046.

- guardian_B, log-length adjusted=False: mean group eta-squared 0.4297.

- reuters, log-length adjusted=False: mean group eta-squared 0.2113.

- guardian_A, log-length adjusted=True: mean group eta-squared 0.3948.

- guardian_B, log-length adjusted=True: mean group eta-squared 0.4143.

- reuters, log-length adjusted=True: mean group eta-squared 0.1809.

- Reuters remove Sentence length: validation macro-F1 change -0.0134 (selected C 0.1).

- Reuters remove Word length: validation macro-F1 change +0.0006 (selected C 0.1).

- Reuters remove Vocabulary richness: validation macro-F1 change -0.0194 (selected C 1).

- Reuters remove Other character/token ratios: validation macro-F1 change +0.0006 (selected C 0.1).

- Reuters remove Punctuation: validation macro-F1 change -0.0714 (selected C 0.1).

- Reuters remove Function words: validation macro-F1 change -0.0931 (selected C 1).

On Reuters validation, removing function words or punctuation has the largest measured losses among these six leave-one-group-out comparisons. Very small gains after removing word-length or other ratios are within an exploratory single-validation comparison, not evidence of a reliably superior feature set.

- Corrected Guardian A, remove Punctuation: validation macro-F1 change -0.0801.

- Corrected Guardian A, remove Function words: validation macro-F1 change -0.1153.

- Corrected Guardian B, remove Punctuation: validation macro-F1 change -0.0824.

- Corrected Guardian B, remove Function words: validation macro-F1 change +0.1230.

The Guardian B function-word ablation improves validation macro-F1 by 0.1230, contrasting with losses on Guardian A and Reuters. Feature usefulness depends on protocol and correlated alternatives; the six groups are not universally ranked by these exploratory ablations.

Coefficients and ablation changes are predictive associations under correlated features/regularization, not definitive causal feature importance. Corrected Guardian ablations were reused without new test optimization.



## Accessible topic information



- tfidf: Guardian A topic accuracy 69.72%, macro-F1 0.6927.

- tfidf_author_centered: Guardian A topic accuracy 55.05%, macro-F1 0.5388.

- stylometry: Guardian A topic accuracy 32.11%, macro-F1 0.3121.

- stylometry_author_centered: Guardian A topic accuracy 32.11%, macro-F1 0.3164.

- minilm: Guardian A topic accuracy 77.98%, macro-F1 0.7719.

- minilm_author_centered: Guardian A topic accuracy 77.98%, macro-F1 0.7680.

- majority: Guardian A topic accuracy 44.95%, macro-F1 0.2068.

The main probes use all three topics in every split. Author centroids and all scaling/SVD use training only. TF-IDF author-centering also reduces to 32 SVD dimensions, so its difference includes projection as well as centering. Oracle known-author centering is a nuisance sensitivity, not a deployable author-independent design. Successful probes show linearly accessible topic information, not that the authorship classifier uses it; weak probes do not prove absence. No Reuters topics were invented.



## Errors and formatting



- Guardian pool: 26 BR-tag articles, 48 recognized-tag articles, 49 broad candidates, 0 compact own-name candidates, 0 email candidates. Prior 27-ID list unavailable; current flags describe corrected inputs; identity equivalence to the old list is not asserted. Name/email flags are candidates, not verified label leakage; URLs, quoted names or ordinary prose can trigger them.

- Formatting sensitivity guardian_A, minilm: macro-F1 0.3239 -> 0.3079; difference -0.0160.

- Formatting sensitivity guardian_A, stylometry: macro-F1 0.7292 -> 0.7075; difference -0.0218.

- Formatting sensitivity guardian_A, tfidf: macro-F1 0.4718 -> 0.4718; difference +0.0000.

- Formatting sensitivity guardian_B, minilm: macro-F1 0.3667 -> 0.3601; difference -0.0067.

- Formatting sensitivity guardian_B, stylometry: macro-F1 0.6677 -> 0.6873; difference +0.0196.

- Formatting sensitivity guardian_B, tfidf: macro-F1 0.4805 -> 0.4724; difference -0.0081.

- guardian_A, tfidf: hugoyoung -> martinkettle, 0 official test errors.

- guardian_A, tfidf: martinkettle -> hugoyoung, 1 official test errors.

- guardian_A, stylometry: hugoyoung -> martinkettle, 0 official test errors.

- guardian_A, stylometry: martinkettle -> hugoyoung, 4 official test errors.

- guardian_A, minilm: hugoyoung -> martinkettle, 2 official test errors.

- guardian_A, minilm: martinkettle -> hugoyoung, 3 official test errors.

- guardian_B, tfidf: hugoyoung -> martinkettle, 0 official test errors.

- guardian_B, tfidf: martinkettle -> hugoyoung, 2 official test errors.

- guardian_B, stylometry: hugoyoung -> martinkettle, 0 official test errors.

- guardian_B, stylometry: martinkettle -> hugoyoung, 1 official test errors.

- guardian_B, minilm: hugoyoung -> martinkettle, 1 official test errors.

- guardian_B, minilm: martinkettle -> hugoyoung, 2 official test errors.

- guardian_A: stylometry recovers 29 official TF-IDF test errors (article-level outcomes, not a new tuned model).

  First frozen-hash selected recovery case: Guardian/Guardian_original/Politics/georgemonbiot/006.txt; actual georgemonbiot, TF-IDF willhutton, stylometry georgemonbiot; 1140 words, mean sentence length 17.81, type-token ratio 0.443, the frequency 0.0588, comma frequency 0.0107. The saved case table provides top-term counts. These measurements describe an example and do not identify the cause of its prediction.

- guardian_B: stylometry recovers 27 official TF-IDF test errors (article-level outcomes, not a new tuned model).

  First frozen-hash selected recovery case: Guardian/Guardian_original/World/hugoyoung/004.txt; actual hugoyoung, TF-IDF catherinebennett, stylometry hugoyoung; 1200 words, mean sentence length 17.91, type-token ratio 0.448, the frequency 0.0700, comma frequency 0.0121. The saved case table provides top-term counts. These measurements describe an example and do not identify the cause of its prediction.

- reuters: stylometry recovers 24 official TF-IDF test errors (article-level outcomes, not a new tuned model).

  First frozen-hash selected recovery case: C50test/ScottHillis/375417newsML.txt; actual ScottHillis, TF-IDF JaneMacartney, stylometry ScottHillis; 577 words, mean sentence length 21.37, type-token ratio 0.475, the frequency 0.0641, comma frequency 0.0088. The saved case table provides top-term counts. These measurements describe an example and do not identify the cause of its prediction.

- guardian_A training-only profiles: Hugo Young / Martin Kettle mean sentence length 17.36/27.41; of frequency 0.0274/0.0371; comma frequency 0.0106/0.0095. Mean differences do not eliminate within-author overlap or explain individual confusions causally.

- guardian_B training-only profiles: Hugo Young / Martin Kettle mean sentence length 17.24/21.72; of frequency 0.0376/0.0344; comma frequency 0.0099/0.0099. Mean differences do not eliminate within-author overlap or explain individual confusions causally.

Reuters recurrent neural errors include TanEeLyn -> PeterHumphrey (125/138/135 errors summed over frozen/partial/full three-seed predictions), plus ScottHillis and JaneMacartney confusions. Totals repeat predictions on the same test articles, not independent new articles. Selected case summaries follow frozen hash rules, report candidate denominators, and contain only metadata/term counts/numerical features. Neither an anecdote nor a formatting association establishes a causal explanation.



## Uncertainty and fine-tuning



- guardian_A, full minus frozen neural head: macro-F1 difference +0.1303, paired author-stratified 95% interval [+0.0623, +0.1950].

- guardian_B, full minus frozen neural head: macro-F1 difference +0.3002, paired author-stratified 95% interval [+0.2241, +0.3689].

- reuters, full minus frozen neural head: macro-F1 difference -0.0118, paired author-stratified 95% interval [-0.0328, +0.0102].

Bootstrap intervals use 10,000 fixed-author-support resamples, explicit label sets and paired document identities. Reuters neural mean intervals jointly resample IDs across the three trained models and are conditional on those models. Seed SD is distinct from finite-test uncertainty. Guardian A/B have different test cohorts and are not naively paired or assumed independent. Many exploratory comparisons are not multiplicity-adjusted, and three seeds do not establish broad robustness.

Guardian full train/validation macro-F1 gaps were about 0.407/0.527; Reuters mean full gap was about 0.058. These observations are consistent with different generalization behavior, but different corpora/authors/optimization exposure prevent a dataset-size-only causal claim. The weak Guardian head used unit vectors and a short fixed AdamW budget versus standardized, differently regularized historical LR; no implementation defect was found. Missing per-epoch training F1 was not invented.

Cached frozen heads had mean training actions about 16s on Reuters, partial about 848s, full about 1746s, before these scientific analyses. Fine-tuning costs substantially more compute/memory without a mean Reuters macro-F1 improvement. Cached runtimes exclude prior encoder inference. All official models, splits and scores are preserved.



## Supported answer and remaining uncertainty



The evidence supports a mixture of signals: explicit stylometric measurements are useful, content-sensitive representations expose topic information, and masking/formatting are imperfect interventions with measurable artificial-feature effects. No result proves pure author-specific style or a clean style/topic separation. Which exact cues drive a prediction, how results generalize to new authors/corpora/topics, and the role of training size versus corpus/editorial differences remain uncertain.

Verified numerical observations are separated above from plausible hypotheses (editorial standardization, semantic emphasis, limited optimization) and unsupported claims (causal topic dependence, pure style recognition, robustness from three seeds). Retain the existing usage/reuse caveats. Stop before Phase 4 final deliverables.
