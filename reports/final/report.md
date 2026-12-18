# Authorship Attribution: Stylometric Features vs. Embeddings

**Final academic research report**

Fourth-year Computer and Communication Engineering | Natural Language Processing

**Research question:** Does an authorship attribution classifier learn author-specific writing style, or does it rely on the topics of the articles?

Prepared from the completed project notebooks, implementation, manifests and saved results, Phases 1–6.

14 November 2026

Author, institution and supervisor details were not supplied. Add the required submission details before handing in the report.

**Study status:** completed computational experiments and exploratory analysis. This report does not present the study as preregistered, causally identified, or a resolution of the documented dataset-usage uncertainty.

<!-- pagebreak -->

## Abstract

Authorship attribution can succeed through a mixture of writing habits, subject preferences and contextual signals. This project compares four document representations with Logistic Regression on a prepared Guardian opinion-article benchmark: word TF-IDF, 93 explicit stylometric measurements, frozen MiniLM embeddings and frozen MPNet embeddings. The final corpus contains 284 articles by 13 authors. Experiment A uses a mixed-topic, author-stratified allocation; Experiment B trains on Politics, validates on UK and tests on World. Both use 97 training, 78 validation and 109 test articles, with exactly matched author-level split quotas. Model selection uses validation data, and fitted vocabularies or scalers use training data only.

Stylometry gives the strongest observed results: 74.31% accuracy and 0.7292 macro-F1 in A, and 68.81% and 0.6677 in B. TF-IDF reaches 51.38% and 52.29% accuracy; MiniLM reaches 33.94% and 38.53%; MPNet reaches 32.11% and 29.36%. Long articles are fully covered at the tokenizer level using non-overlapping chunks and token-count-weighted means of normalized chunk embeddings. Neither encoder is fine-tuned within the project. MPNet is explicitly an exploratory follow-up after observing MiniLM tests.

Validation-only stylometric ablations show consistent losses when punctuation is removed, but contrasting function-word effects across A and B. Existing predictions reveal recurring Hugo Young–Martin Kettle confusions and substantial recovery of low-recall TF-IDF authors by stylometry. These findings demonstrate representation-dependent predictive performance on fixed splits. They do not establish that stylometry isolates author-specific style or that topic causes the observed A/B differences: the experiments have different test identities and share documents across roles. Small samples, imbalance, repeated exploratory analysis and uncertain corpus usage rights constrain interpretation and future reuse.

## Contents

<!-- toc -->

<!-- pagebreak -->

## 1. Introduction and research objectives

Authorship attribution assigns a text to one of a set of candidate writers. It is attractive because writers may differ in punctuation, word choice, sentence length and discourse habits. However, a classifier can also exploit what a writer discusses. A journalist who repeatedly covers particular institutions, politicians or events may be identifiable through content without exhibiting a distinctive, topic-independent style. A successful prediction therefore does not, by itself, explain the information responsible for that prediction.

The central question in this project is whether the classifier learns author-specific writing style or relies on article topics. Following the distinction between attribution techniques and the evidence they provide [1], the project treats this as a question about predictive behavior under changes in the data distribution. It does not assume that a numerical feature called “stylometric” is free of topic information, or that a dense embedding represents semantics alone. Both categories can mix several signals.

### 1.1 Operational research objectives

The first objective is to compare four representations under a common classification framework. Word TF-IDF provides a lexical baseline. Explicit numerical measurements expose a small, understandable set of writing characteristics. Two pretrained sentence encoders provide transferable dense features without updating their neural weights. Logistic Regression is used throughout so that the main comparison concerns representation rather than unrelated classifier families.

The second objective is to compare mixed-topic attribution with topic-held-out attribution while matching the amount of training data and author support. Experiment A mixes Politics, UK and World articles within each split. Experiment B holds those topics apart. Exact per-author quotas are matched, avoiding a straightforward explanation in which one experiment simply supplies more examples for a class. Content, article identity and other unobserved conditions are not matched, so the comparison remains observational.

The third objective is interpretability. Saved lexical features, stylometric coefficients, validation ablations and author-level errors are examined together. This combination asks which measurements retain useful predictive information, whether aggregate scores conceal weak authors, and whether seemingly similar authors are confused by several methods. It also checks whether a larger sentence encoder remedies the original MiniLM result, while retaining that original result in the record.

### 1.2 Scope of the contribution

The contribution is a reproducible university-scale benchmark and a bounded interpretation of its outcomes. The system performs closed-set, single-label classification among 13 known authors. It does not identify unknown authors, verify the authenticity of a disputed article, or deliver forensic evidence. No model is trained during report generation. Every experimental score in this report is checked against saved predictions and confusion matrices rather than accepted from a narrative summary alone.

The outcome is deliberately narrower than a claim that one model family is universally best. Stronger stylometric results here motivate further controlled study; they cannot settle the general relationship between topic and style.

<!-- pagebreak -->

## 2. Related work and theoretical background

Stamatatos’ survey organizes authorship attribution around choices of text representation, learning method and evaluation setting [1]. This project follows that separation: interpreting an author prediction requires attention to both the features and the conditions under which training and test examples were collected. Feature names alone do not determine what a model has learned.

### 2.1 Authorship across topics and genres

The Guardian corpus study examined attribution when thematic area or genre changes, providing the provenance for the dataset used here [2]. The original paper describes a larger corpus than the downloaded benchmark and reports collecting article bodies through the Guardian API. Later text-distortion work sought to mask topic-related information while retaining other textual characteristics [3]. It supplies useful motivation for separating topical content from attribution signals. This project does not implement those distortion methods or reproduce their published scores; it uses its own documented preparation, splits and models.

### 2.2 Sparse lexical and explicit numerical representations

Term weighting has a long history in document representation. Salton and Buckley compare weighting approaches for automatic text retrieval [4]. TF-IDF combines within-document occurrence with a measure of corpus specificity. In this project, it acts as an author classifier’s input rather than a retrieval score. Its learned vocabulary can include entities and topics as well as function words and recurring expressions.

Logistic Regression maps numerical features to class probabilities through a linear score and a logistic or softmax transformation. Regularization constrains the fitted weights; standard statistical-learning treatments discuss such linear classification models [5]. Using one regularized classifier across representations improves comparability, although different feature geometries and dimensions mean that it does not equalize every aspect of model capacity.

### 2.3 Transformer encoders and sentence embeddings

The Transformer introduced attention-based sequence modeling without recurrent or convolutional layers in its original architecture [6]. Sentence-BERT subsequently used siamese/triplet-network training to obtain sentence embeddings suitable for efficient semantic comparison [7]. Such representations are not automatically specialized for authorship. A semantic representation can discard, compress or entangle differences that matter for distinguishing writers.

MiniLM studies task-agnostic compression through self-attention distillation [8]. MPNet combines masked and permuted pretraining ideas [9]. These papers explain the model families, not the precise behavior of the sentence-embedding checkpoints used in this project. Here, both downloaded checkpoints already contain pretrained sentence-level representations; neither is updated using Guardian author labels.

### 2.4 Evaluation and implementation sources

Macro-F1 needs an explicit definition: averaging per-class F1 is not generally the same as taking the harmonic mean of macro-precision and macro-recall [10]. This report uses the former throughout. Scikit-learn supplies the actual vectorization, scaling, classifiers and metrics [11]. The exact MiniLM and MPNet checkpoints are additionally documented by their model cards [12], [13]; the saved local configurations and artifact hashes determine the executed revisions. Literature provides context, while local experimental artifacts remain the authority for this report’s implementation details and results.

<!-- pagebreak -->

## 3. Dataset description and preprocessing

### 3.1 Provenance and final scope

The project audited `Efstathios/guardian_authorship` at Hugging Face revision `c597cae2314ea05de6792a5a7d5f1185f639d2a0`. Its public loading script points to a Dropbox archive. The script was inspected as data rather than executed as remote Python code. The dataset card cites the Guardian studies and reports an unknown article license [14]. This is not treated as either a grant or a universal prohibition; the project’s separate licensing review records the unresolved issue.

The original Guardian paper describes 1,004 documents, whereas the downloaded archive inspected here contains 444 file records. These are different corpus scopes, not a discrepancy in the final model results. The benchmark caps each author/category at at most ten articles. The original categories include four opinion areas and a separate book-review genre. The final experiment excludes Books and retains a common opinion-article pool for all methods.

Table 1 separates stages and diagnostics. Its rows must not be added together: fallback decoding and multiline recovery describe overlapping properties of the original files. The clean opinion pool contains 333 articles across Politics, UK, World and Society. The 49 clean Society articles remain diagnostic-only, leaving 284 primary articles across the three experimental topics. Their counts are Politics 97, UK 78 and World 109.

Table 1. Corpus scope and preparation diagnostics; stage and diagnostic rows overlap.

<!-- table:curation -->
| Stage / diagnostic | Articles / files |
| --- | --- |
| Original archive records | 444 |
| Opinion articles before cleaning | 381 |
| Book reviews (excluded genre) | 63 |
| Files failing strict UTF-8 (CP1252 fallback) | 131 |
| Multiline files recovered | 13 |
| Clean opinion pool after exclusions | 333 |
| Clean Society articles, diagnostic only | 49 |
| Primary Politics/UK/World pool | 284 |
<!-- /table:curation -->

Article length in the final manifests is a whitespace-word count, not a Transformer token count or the stylometric word-token definition. It ranges from 239 to 4484 words, with median 1140 and mean 1038.02. These lengths motivate complete-document chunking rather than first-window truncation. They also matter for vocabulary-richness measures: a long article offers more opportunities for repetition and new types than a short one.

All 13 authors pass the preparation policy’s pragmatic minimum of three clean documents in each required topic. A stricter floor of five would leave only seven authors, not a justified ten-author sample. The project therefore retains the actual eligible 13-author set. It does not choose authors through classifier performance. Table 2, in Section 4, reports the resulting author support explicitly.

<!-- pagebreak -->

### 3.2 Text recovery and exclusions

The original loader’s first-line behavior and lossy decoding were unsuitable for a comparison based on writing characteristics. Preparation reads complete files, attempts strict UTF-8, and falls back to strict Windows-1252 when UTF-8 fails. Each decode must round-trip exactly to its source bytes. There are 313 UTF-8 files and 131 fallback files in the original archive. Observed legacy punctuation supports the fallback, but it does not establish the historical encoding of every file.

Only CRLF/CR-to-LF newline unification is applied to the recovered model text. Preparation does not lowercase it, remove punctuation, correct spelling or apply duplicate-detection normalization to it. Thirteen previously first-line-truncated files regain their remaining content. Lowercasing in TF-IDF and within pretrained tokenizers occurs later as representation-specific processing; it does not overwrite article text.

Unrecoverable internal controls are not repaired by guessing. Forty-five original files contain unresolved characters, including 39 opinion files. The preparation policy quarantines text with unexpected controls or replacement characters from primary modeling. This conservative decision protects feature integrity but may also change the sample distribution. Genre exclusion and corruption flags can overlap; the decision ledger preserves combined reasons rather than pretending each diagnostic is a separate discarded record.

### 3.3 Duplicate review and leakage checks

Duplicate detection uses NFKC/casefold/whitespace-normalized hashes and exhaustive pairwise word five-shingle comparisons. Candidate thresholds are Jaccard similarity at least 0.80, or containment at least 0.90 with at least 50 common shingles. Eight candidate pairs were reviewed using recovered full texts and token alignment. The source code records explicit decisions for those pairs; it does not establish an independent, blinded assessment.

Confirmed same-topic copies use the first eligible lexicographic file path. Cross-topic reuse or composite groups are quarantined as a whole because assigning them across topic holdouts could leak repeated content. Examples include Hoggart’s Society/UK repeat, Young’s Politics/Society variants and Bennett’s UK/World containment case. The original archive is retained; the pipeline neither deletes source articles nor relabels ambiguous topics to improve scores.

The final checks establish one assignment per record, author coverage in every split, disjoint B topics, matched author-level split counts, and no detected duplicate candidate pair or raw/recovered/normalized hash group crossing a split within either experiment. Later loading joins each manifest by `record_id`, verifies `clean_sha256`, and rejects missing or blank texts or one-to-many joins. Transformer chunks remain within their parent document; chunks are never split as independent examples.

These safeguards address detected lexical reuse and implementation leakage. They do not exclude shared events, quotations, undetected paraphrases, unknown editorial copying, or pretrained exposure. “Zero detected crossing candidates” is therefore the supported statement, rather than “the data is guaranteed leakage-free.”

<!-- pagebreak -->

## 4. Experimental design

### 4.1 Matched quantities and author coverage

Every method reads the same 284-record primary pool and the same persisted manifests. Experiment B assigns Politics to training, UK to validation and World to test. Experiment A sorts records within author, uses a NumPy random permutation at seed 42, and allocates that author’s exact B quotas to training, validation and test. It is mixed-topic and author-stratified, but not topic-stratified. Both experiments contain 97/78/109 articles and all 13 authors in each split.

Table 2 is both the support table and the author-code key for the confusion matrices and per-author figures. Because A matches B’s quotas, the table applies to both experiments. It demonstrates a useful control over sample quantity and class priors, but also reveals the small samples: several authors have only four or five training articles, and Roy Hattersley has three test articles.

Table 2. Author codes and identical per-author split sizes in A and B.

<!-- table:support -->
| Code | Author | Train | Validation | Test |
| --- | --- | --- | --- | --- |
| CB | Catherine Bennett | 10 | 9 | 8 |
| GM | George Monbiot | 6 | 3 | 9 |
| HY | Hugo Young | 7 | 5 | 9 |
| JF | Jonathan Freedland | 8 | 10 | 10 |
| MK | Martin Kettle | 5 | 3 | 10 |
| MR | Mary Riddell | 5 | 8 | 8 |
| NC | Nick Cohen | 8 | 4 | 9 |
| PP | Peter Preston | 10 | 9 | 9 |
| PT | Polly Toynbee | 8 | 5 | 9 |
| RH | Roy Hattersley | 8 | 7 | 3 |
| SH | Simon Hoggart | 8 | 5 | 5 |
| WH | Will Hutton | 10 | 4 | 10 |
| ZW | Zoe Williams | 4 | 6 | 10 |
<!-- /table:support -->

Training data fits all corpus-dependent transformations and classifier parameters. Validation data selects C from a fixed candidate set. The chosen training-fitted model is retained; no training-plus-validation refit is performed. Test labels are used to describe final performance, not select C. Both experiments finish their within-phase validation selection before either final test is scored.

This staged workflow does not imply formal preregistration. Model families were implemented over successive project phases. MPNet specifically followed inspection of MiniLM test results, and Phase 6 ablations followed inspection of all main tests. Those follow-ups are explicitly exploratory. The report preserves all original scores instead of reporting only a favorable later model.

<!-- pagebreak -->

### 4.2 Topic composition and experiment dependence

Table 3 and Figure 1 show the actual manifest composition. In A, all three topics occur in each split, but their proportions differ. In B, each split contains a single topic. UK validation is itself a domain-shifted tuning condition relative to Politics training. World evaluation tests another topic transition, so validation is not a direct sample of that final domain.

Table 3. Actual topic counts by experiment and split.

<!-- table:topics -->
| Experiment | Split | Politics | UK | World |
| --- | --- | --- | --- | --- |
| A | train | 34 | 28 | 35 |
| A | validation | 29 | 24 | 25 |
| A | test | 34 | 26 | 49 |
| B | train | 97 | 0 | 0 |
| B | validation | 0 | 78 | 0 |
| B | test | 0 | 0 | 109 |
<!-- /table:topics -->

![Figure 1. Topic composition from the fixed manifests; the experiments match split sizes, not article identities or topic proportions.](figures/figure_01_topic_composition.png)

Exactly 49 articles belong to both test sets. Of B’s 109 World test articles, 35 occur in A’s training split and 25 in A’s validation split; the remaining 49 are in A’s test split. This is not a within-experiment train/test overlap: A’s and B’s pipelines are fitted independently. It does make the two experiments statistically dependent and creates a risk if results from one are used to redesign the other.

Consequently, an A-to-B drop is compatible with topic sensitivity but is not its causal estimate. Topic, training content, test article identity, document length and unknown publication-time effects can change together. Conversely, an improvement in B does not prove topic independence: B’s test sample may be easier for that representation. The research question is investigated through these contrasting conditions, not resolved by treating their scores as a controlled intervention on topic alone.

<!-- pagebreak -->

## 5. Models and implementation

### 5.1 Common classifier and lexical baseline

All representations feed a multiclass Logistic Regression classifier. For class k and feature vector x, the model forms `score_k = w_k^T x + b_k`, with softmax probabilities across 13 classes. Prediction is the largest score. This is a regularized linear decision rule, not evidence that the author-generating process is linear [5].

The executed scikit-learn configuration is L2 regularization, solver `lbfgs`, `max_iter=2000`, `tol=0.0001`, and `random_state=42`. C candidates are `[0.1, 1, 10]`; larger C weakens regularization. No class weighting is used. Convergence warnings are treated as errors. Explicit features and embeddings use a separate training-fitted StandardScaler in each experiment. The original TF-IDF vectors already receive document L2 normalization and are not passed through this scaler.

Table 4 records dimensions, scaling and validation-selected C. The search selects highest validation macro-F1. TF-IDF, stylometry and Phase 6 break exact ties by accuracy and then smaller C; the two embedding phases break ties by smaller C only. This minor procedural difference is reported rather than silently harmonized. It does not change any observed selection: the winning validation macro-F1 is unique in these saved main-model searches.

Table 4. Representations and executed classifier settings; all use the same C candidate set.

<!-- table:representations -->
| Representation | Dimensions A / B | Scaling | Selected C A / B |
| --- | --- | --- | --- |
| Word TF-IDF | 5863 / 5715 | L2 document norm | 10 / 10 |
| Stylometry | 93 / 93 | Training StandardScaler | 1 / 1 |
| MiniLM | 384 / 384 | Training StandardScaler | 10 / 10 |
| MPNet | 768 / 768 | Training StandardScaler | 10 / 10 |
<!-- /table:representations -->

### 5.2 Word TF-IDF

Each experiment fits its own `TfidfVectorizer` on training texts only. Features are lowercase word unigrams; no stop-word list is removed. `min_df=2` excludes training singletons; `max_df=1.0` keeps even ubiquitous terms. Term frequency is sublinear: `tf'(t,d)=1+ln(tf(t,d))` for positive counts. Smoothed IDF is `ln((1+n_train)/(1+df_train(t)))+1`. Their product is L2-normalized per article. These are the implemented settings, not a claim that every TF-IDF system uses the same formula.

Validation and test texts use the fitted vocabulary and IDF unchanged. Training vocabularies contain 5863 terms in A and 5715 in B. Words unseen in training receive no feature coordinate. The default word tokenizer excludes punctuation and one-character tokens, limiting this baseline’s access to some writing-style signals. It nevertheless retains function words of sufficient length and can exploit topical vocabulary, entities and phrasing. It is a reasonable lexical reference, not an exhaustive search over lexical attribution methods.

<!-- pagebreak -->

### 5.3 Interpretable stylometric measurements

The extractor computes 93 fixed, document-local numerical features without learning a corpus vocabulary or reading author/topic metadata. The Phase 6 partition in Table 5 covers each feature exactly once. Definitions come from the saved feature descriptions and source code; the complete mapping is also provided as `tables/feature_definitions.csv` alongside this report.

Table 5. The six groups of existing stylometric features; counts sum to 93.

<!-- table:groups -->
| Group | Features | Measurements |
| --- | --- | --- |
| Punctuation | 12 | Overall punctuation and eleven character-specific rates |
| Function words | 69 | Fixed exact-token frequencies |
| Sentence length | 2 | Mean and population SD of words per sentence segment |
| Word length | 4 | Mean/SD letter counts; short/long word ratios |
| Vocabulary richness | 2 | Type-token and hapax-token ratios |
| Other ratios | 4 | Apostrophe-containing words, uppercase, digits, whitespace |
<!-- /table:groups -->

Words are Unicode letter sequences, allowing internal straight or curly apostrophes. Digits are not word tokens, and hyphens split words. Word length counts letters rather than internal apostrophes. Types and function-word matches use casefolding, with curly apostrophes normalized. Contractions remain whole tokens, so “it’s” does not increment the exact `it` or `is` frequency. The apostrophe-containing-word feature includes possessives and should not be interpreted as a linguistically complete contraction detector.

Sentence boundaries are runs of `.?!` followed by optional closing quotation/bracket characters and whitespace or text end. Wordless segments are ignored; a final unterminated segment counts as a sentence. Means and population standard deviations summarize word counts per segment. Abbreviations can create false boundaries: these are reproducible length proxies, not a syntactic parser.

Vocabulary richness is measured by distinct casefolded types divided by token count, and types occurring once divided by token count. Short words have at most three letters; long words have at least seven. Function-word rates divide exact-token counts by all word tokens. Punctuation frequencies divide character counts by original text length, including whitespace; the overall punctuation feature uses Unicode category P. Uppercase frequency divides uppercase letters by all letters, while digit and whitespace frequencies use all characters as denominator. Zero denominators yield zero; loading rejects missing or empty articles.

A 93-dimensional row is generated independently for every article. The same numerical row can therefore be reused in A and B without cross-document fitting. StandardScaler then learns means and population variances from that experiment’s training rows only. The fitted scale is reused for validation/test. Feature magnitudes become comparable for regularized classification, but correlations remain. Calling these measurements interpretable does not imply they are independent of content, quotations, editing or article length.

<!-- pagebreak -->

### 5.4 Frozen document embeddings from sentence encoders

MiniLM uses `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. MPNet uses `sentence-transformers/all-mpnet-base-v2`, revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`. They produce 384 and 768 dimensions respectively. The model cards [12], [13] motivate attention-mask-aware mean pooling. The project loads standard pretrained weights through Hugging Face AutoModel, disables remote custom code, sets evaluation mode, freezes every parameter and uses inference mode. The checkpoints’ earlier sentence-embedding training is distinct from this project: no Guardian-based neural fine-tuning occurs.

Articles are tokenized completely without truncation, then sliced into non-overlapping token-ID windows. Slices are not decoded and re-tokenized. The permitted total length is the minimum of the saved sentence limit, tokenizer limit and usable backbone position capacity; special tokens are reserved before assigning article-token capacity. Table 6 shows the resulting limits and observed chunk totals. Both tokenizers produce 376751 article tokens over this pool, but their identical aggregate count does not imply identical learned representations.

Table 6. Executed chunking configurations and counts over the same 284 articles.

<!-- table:chunks -->
| Encoder | Dimension | Total limit | Content limit | Total chunks |
| --- | --- | --- | --- | --- |
| MiniLM | 384 | 256 | 254 | 1607 |
| MPNet | 768 | 384 | 382 | 1105 |
<!-- /table:chunks -->

MiniLM’s sentence limit is 256 even though its backbone permits longer input. MPNet’s saved sentence limit is 384, tokenizer limit 512 and nonpadding backbone capacity 512. Each single-sequence input adds two special tokens. MPNet does not accept BERT token-type IDs, so a small adapter suppresses those IDs while reusing Phase 5’s unchanged slicing, pooling and cache code. Tokenizer configuration, special tokens and model/source hashes are saved explicitly.

Within each chunk, hidden states are averaged over non-padding positions, including special tokens, and L2-normalized. If z_j is this normalized vector and n_j is its article-token count excluding special/padding tokens, the document representation is `normalize(sum_j(n_j*z_j)/sum_j(n_j))`. The final short chunk is retained. Every article token is covered once; tokenization itself is not a lossless character representation. Blank or zero-token input raises an error.

Both encoders run in float32 on CPU with four threads, using chunk batches of 16 for MiniLM and four for MPNet. Caches are keyed by record ID, clean text hash and model/preprocessing identity. One frozen embedding per article is shared across A/B; scalers and classifiers remain independent. Complete token coverage avoids first-window loss, but weighted means discard cross-chunk order and attention. Thus the design controls the downstream learner without giving either encoder a full-document contextual pass.

<!-- pagebreak -->

## 6. Experimental results

### 6.1 Main test comparison

Table 7 reports the verified comparison requested for the final report. Figure 2 visualizes the same values. Accuracy is correct predictions divided by 109. For author k, precision is `TP_k/(TP_k+FP_k)` and recall is `TP_k/(TP_k+FN_k)`. Per-author F1 is their harmonic mean, and macro-F1 is the arithmetic mean of the 13 author F1 scores. Undefined class metrics are set to zero. Macro-precision and macro-recall are also arithmetic author-level means. Macro-F1 is not computed as the harmonic mean of those two macro means.

Table 7. Final test accuracy and macro-F1; rows are representations, not independent replications.

<!-- table:main -->
| Representation | A accuracy | A macro-F1 | B accuracy | B macro-F1 |
| --- | --- | --- | --- | --- |
| TF-IDF | 51.38% | 0.4718 | 52.29% | 0.4805 |
| Stylometry | 74.31% | 0.7292 | 68.81% | 0.6677 |
| MiniLM | 33.94% | 0.3239 | 38.53% | 0.3667 |
| MPNet | 32.11% | 0.3017 | 29.36% | 0.2708 |
<!-- /table:main -->

![Figure 2. Actual test accuracy and macro-F1 for all four representations; A and B use different test article identities.](figures/figure_02_main_results.png)

Stylometry ranks first on both metrics in both experiments. Relative to TF-IDF, its accuracy gains are 22.94 percentage points in A and 16.51 in B; macro-F1 gains are 0.2575 and 0.1872. Those gains are substantial on these fixed splits, but they are descriptive differences rather than estimated population effects with confidence intervals.

MiniLM is below both lexical and explicit-feature baselines here. The larger MPNet checkpoint does not remedy that outcome: compared with MiniLM, MPNet loses 1.83 accuracy percentage points and 0.0222 macro-F1 in A, and 9.17 points and 0.0960 in B. Preserving those unfavorable results is essential because Phase 5B was prompted by the first encoder’s scores. The supported conclusion concerns these two frozen, chunk-pooled sentence encoders with this learner and dataset, not every Transformer architecture or authorship task.

<!-- pagebreak -->

### 6.2 Validation selection and complete aggregate metrics

Table 8 records the selected validation scores. TF-IDF, MiniLM and MPNet select C=10 in both experiments; stylometry selects C=1 in both. MPNet A illustrates why accuracy is not the selection criterion: another candidate has slightly greater validation accuracy, but C=10 has the highest validation macro-F1. The complete candidate tables remain in the source result folders. Test performance does not change those selections.

Table 8. Validation-selected configurations and their original validation performance.

<!-- table:validation -->
| Representation | Experiment | C | Val. accuracy | Val. macro-F1 |
| --- | --- | --- | --- | --- |
| TF-IDF | A | 10 | 0.5769 | 0.4958 |
| TF-IDF | B | 10 | 0.4615 | 0.3641 |
| Stylometry | A | 1 | 0.7564 | 0.7153 |
| Stylometry | B | 1 | 0.6923 | 0.6395 |
| MiniLM | A | 10 | 0.4359 | 0.4036 |
| MiniLM | B | 10 | 0.3462 | 0.2965 |
| MPNet | A | 10 | 0.4231 | 0.3945 |
| MPNet | B | 10 | 0.2692 | 0.2027 |
<!-- /table:validation -->

Table 9 supplies macro-precision, macro-recall and the number of correct test articles. Percentages in Table 7 are accuracy multiplied by 100; the decimals here are author-averaged metrics. In this closed-set setting, saved balanced accuracy equals macro-recall, so it is not presented as an additional independent result. Micro-averaged recall would equal accuracy and is not substituted for macro-recall.

Table 9. Complete aggregate test metrics; P and R denote macro-precision and macro-recall.

<!-- table:metrics -->
| Representation | Exp. | Correct / 109 | Macro P | Macro R | Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| TF-IDF | A | 56 | 0.5260 | 0.5444 | 0.4718 |
| TF-IDF | B | 57 | 0.5004 | 0.5419 | 0.4805 |
| Stylometry | A | 81 | 0.7848 | 0.7538 | 0.7292 |
| Stylometry | B | 75 | 0.7276 | 0.6872 | 0.6677 |
| MiniLM | A | 37 | 0.3240 | 0.3434 | 0.3239 |
| MiniLM | B | 42 | 0.4491 | 0.3618 | 0.3667 |
| MPNet | A | 35 | 0.3260 | 0.3233 | 0.3017 |
| MPNet | B | 32 | 0.3292 | 0.2729 | 0.2708 |
<!-- /table:metrics -->

The direction of A/B change differs by representation. TF-IDF and MiniLM improve slightly in B, while stylometry and MPNet decline. Consequently, the results do not show a universal penalty for the topic-held-out condition. Matching per-author counts removes a quantity/prior difference, but leaves article content and difficulty free to vary. No significance test, uncertainty interval or majority-class baseline experiment was run, and none is invented for this report.

Appendix A provides the full per-author classification reports for all eight method/experiment combinations. Those tables show why precision, recall and F1 should accompany accuracy: a model can predict some writers precisely while missing many of their articles, or obtain high recall through frequent false-positive assignments.

<!-- pagebreak -->

## 7. Stylometric feature ablation

### 7.1 Validation-only protocol and observed effects

Phase 6 removes one of Table 5’s groups at a time. Each retained feature set fits its own training scaler and three C candidates, independently for A/B. The original full-model validation result is read from Phase 4, not retrained. There are 6 groups × 2 experiments × 3 candidates = 36 Logistic Regression fits. No TF-IDF or Transformer model is trained in this analysis, and no ablation is evaluated on the test set.

Table 10 includes all omissions and their selected C. Figure 3 shows differences from the full reference. These are validation values, not the final test macro-F1 values in Table 7. In particular, the full references are 0.7153 and 0.6395, rather than 0.7292 and 0.6677. The different figures refer to different evaluation partitions; they are not inconsistent reports of the same experiment.

Table 10. Exploratory leave-one-group-out validation results; no reduced-feature test result is available.

<!-- table:ablation -->
| Validation feature set | C A | A macro-F1 | C B | B macro-F1 |
| --- | --- | --- | --- | --- |
| Full reference | 1 | 0.7153 | 1 | 0.6395 |
| Without punctuation | 10 | 0.6352 | 1 | 0.5570 |
| Without function words | 0.1 | 0.6018 | 1 | 0.7625 |
| Without sentence length | 0.1 | 0.7237 | 0.1 | 0.6201 |
| Without word length | 10 | 0.7175 | 1 | 0.6617 |
| Without vocabulary richness | 1 | 0.7346 | 0.1 | 0.6090 |
| Without other character/token ratios | 1 | 0.6899 | 0.1 | 0.6109 |
<!-- /table:ablation -->

![Figure 3. Validation macro-F1 changes after removing each group and retuning C; negative bars indicate omission losses, not causal feature effects.](figures/figure_03_ablation.png)

Removing punctuation reduces validation macro-F1 by 0.0801 in A and 0.0824 in B, the clearest consistent group-level loss. Removing function words reduces A by 0.1136 but improves B by 0.1230. Thus their utility is condition-dependent under this protocol. Other character/token ratios show smaller losses in both settings. Sentence length and vocabulary richness have mixed effects, while removing word length gives small validation gains.

The function-word result does not establish that those words are generally harmful in cross-topic attribution. Group size, redundancy, retuned regularization and a single small validation sample can affect the outcome. The 24-feature B variant reaches 0.7625 on validation, but it has no measured final test performance. It is not adopted as a new winning system. Choosing it after these comparisons would require a separately designed evaluation to avoid further adaptive reuse of known tests.

<!-- pagebreak -->

## 8. Per-author error analysis

### 8.1 Uneven success and recovery of lexical errors

Figure 4 compares per-author F1 across all representations using the codes and support counts in Table 2. The full precision/recall/F1 reports in Appendix A provide the corresponding numerical details. A strict Phase 6 consistency criterion asks whether every method has recall at least 0.5 for an author in both experiments. No author meets that criterion. Therefore, “consistently easy” cannot be asserted across all eight evaluations, even though some writers are relatively robust within one condition.

![Figure 4. Per-author test F1 on a common 0–1 color scale; author codes are defined in Table 2 and supports match across methods within each experiment.](figures/figure_04_author_f1.png)

In A, Simon Hoggart’s minimum recall across methods is 0.800 on five test articles; Peter Preston’s is 0.556 on nine, and Catherine Bennett’s is 0.500 on eight. In B, Jonathan Freedland’s minimum is 0.600 on ten. These are descriptive robustness observations, not evidence of stable author properties outside the sampled articles.

Table 11 examines authors whose TF-IDF recall is below 0.5. The threshold is a descriptive analysis rule, not a model-selection rule. Stylometry improves all five such authors in A and four of five in B. B’s exception is George Monbiot: both systems classify two of his nine articles correctly, giving recall 0.222. The improvement is therefore broad but not universal.

Table 11. Matched-record recovery among authors with original TF-IDF recall below 0.5.

<!-- table:recovery -->
| Experiment | Low-recall authors | Improved | TF-IDF errors corrected | New errors |
| --- | --- | --- | --- | --- |
| A | 5 | 5 | 22/43 | 1 |
| B | 5 | 4 | 20/40 | 0 |
<!-- /table:recovery -->

In A this subgroup includes Monbiot, Freedland, Kettle, Riddell and Williams. Stylometry corrects 22 of their 43 TF-IDF errors but introduces one new error on an article TF-IDF got right. In B the subgroup contains Monbiot, Kettle, Riddell, Toynbee and Williams; 20 of 40 errors are corrected with no newly introduced subgroup error. These counts compare identical article IDs within each experiment. They are not independent replications or evidence that the recovered errors were caused by topics.

<!-- pagebreak -->

### 8.2 Recurring confusions and directionality

Figure 5 shows the actual stylometric confusion counts. Correct predictions lie on the diagonal; rows are true authors and columns predicted authors. The code key is Table 2. Zero cells are left unlabelled for legibility. Figure 5 and the reports reveal a distinction that accuracy conceals: in A, Kettle has precision 1.000 but recall 0.300, whereas Preston has recall 1.000 but precision 0.563. A model can be conservative about one author and over-assign another.

![Figure 5. Stylometric test confusion matrices for A and B; counts, not normalized proportions.](figures/figure_05_stylometry_confusions.png)

Hugo Young and Martin Kettle form the most frequent unordered confusion pair when votes from all four methods are combined. In A there are 14 erroneous method/article votes on eight distinct articles; in B there are 13 votes on nine distinct articles. All four methods contribute in each condition. The aggregation is a summary of correlated predictions, not 14 or 13 independent examples.

Table 12 separates the two directions and individual methods. It helps distinguish an asymmetric tendency to label Kettle as Young from a symmetric inability to distinguish them. No explanation based on editorial similarity or shared political interests is established by the pair counts alone; those would require contextual analysis or controlled interventions.

Table 12. Existing Hugo Young (HY)–Martin Kettle (MK) confusion counts by direction.

<!-- table:confusions -->
| Representation | A HY to MK | A MK to HY | B HY to MK | B MK to HY |
| --- | --- | --- | --- | --- |
| TF-IDF | 0 | 1 | 0 | 2 |
| Stylometry | 0 | 4 | 0 | 1 |
| MiniLM | 2 | 3 | 1 | 2 |
| MPNet | 2 | 2 | 5 | 2 |
<!-- /table:confusions -->

Author-level changes can also be large despite matched support. Hoggart’s stylometric recall falls from 1.000 in A to 0.200 in B, while Kettle’s rises from 0.300 to 0.600 and Williams’ from 0.300 to 0.700. The articles differ across tests; these contrasts do not measure changes on the same texts. Appendix B provides the remaining TF-IDF, MiniLM and MPNet confusion matrices so that the stylometric example is not the only visible error pattern.

<!-- pagebreak -->

## 9. Discussion and interpretation

### 9.1 What the evidence demonstrates

Under the implemented fixed-split protocol, the 93-feature stylometric representation outperforms this TF-IDF baseline and both frozen sentence encoders. Its advantage is visible in aggregate scores and in recovery of several authors with weak lexical recall. Punctuation removal causes validation losses in both settings, whereas function-word removal has opposite effects in A and B. These are measured predictive associations within this dataset.

Saved TF-IDF coefficients include Bennett-associated terms such as `diana` and `burrell` in A and `campbell` and `jowell` in B, alongside words such as `really`, `might` and `having`. Names look compatible with entity/topic associations; discourse words may reflect phrasing preferences. Neither category is proof of mechanism. The `br` feature in B could reflect formatting, but the project does not establish that interpretation through an article-level audit or silently clean and retune after seeing tests.

Figure 6 groups original stylometric coefficient magnitudes. Sentence length and vocabulary richness have the largest per-coefficient means in A; vocabulary richness and punctuation lead in B. This does not match the omission ranking exactly. Large coefficients can be assigned to correlated features, and a group can be replaceable when the remaining features and regularization are refitted. Total absolute-coefficient share additionally favors the 69-feature function-word group over two-feature groups.

![Figure 6. Original full-model mean absolute standardized coefficients per feature, grouped by measurement family; this is not causal importance.](figures/figure_06_coefficients.png)

### 9.2 Plausible explanations and unsupported conclusions

One hypothesis is that explicit punctuation and function-word measurements preserve useful author-associated habits more directly than a semantic similarity vector. Another is that high-dimensional embedding classifiers fit poorly with only 97 training articles. Weighted means also discard relationships among chunks. The experiments do not separately manipulate these mechanisms, so they do not identify the cause of encoder underperformance.

The central question cannot be answered as a clean style-versus-topic binary. Stylometry’s performance is compatible with useful writing-pattern signals, but punctuation, sentence length and richness can vary with subject matter, quotations and editorial practice. B does not remove those factors. MiniLM’s improvement in B, together with declines for other representations, also warns against treating any single A/B gap as a universal topic effect. These results suggest further controls rather than proving topic independence, pure style learning or the general unsuitability of Transformers.

<!-- pagebreak -->

## 10. Limitations and threats to validity

### 10.1 Sampling and statistical limitations

The experimental pool has 284 articles, 13 authors and only 97 training articles per experiment. Unequal class support means that a few examples can dominate an author-level rate. For three test articles, one additional correct prediction changes recall by approximately one third. Macro-averaging protects small authors from being hidden by larger ones, but it does not make their estimates precise. The study uses one mixed-topic random seed and one topic-held-out recipe, not repeated independent samples.

No confidence intervals or significance tests were computed. The report therefore does not describe gains as statistically significant. All methods share test examples within an experiment; A/B tests overlap and differ in identity. Treating the eight rows as independent experimental replicates would overstate the evidence. The absence of temporal metadata and article URLs further limits an assessment of event overlap and chronological transfer.

### 10.2 Construct and implementation limitations

The dataset’s coarse topic labels may not capture all themes. Excluding ambiguous reuse and corrupted texts improves integrity while potentially selecting particular author/topic distributions. CP1252 recovery is reversible and evidence-based, but it is not historical proof. The duplicate thresholds detect substantial lexical reuse, not all semantic reuse or quotations. Newline unification and original text preservation do not eliminate editorial or formatting signals already present in source articles.

The stylometric feature set measures accessible proxies, not a complete theory of writing style. Sentence segmentation is heuristic; TTR and hapax ratios depend on length. Function words have ambiguous grammatical uses and are not part-of-speech tagged. Correlated feature groups and uneven group sizes complicate coefficient interpretation. Validation-only ablations reuse the same 78 validation articles and can produce optimistic subset preferences through multiple comparisons, even though their test labels are not used for fitting or C selection.

### 10.3 Model scope and exploratory adaptation

The encoders are frozen sentence-similarity models, not author-adapted or full-document Transformers. No fine-tuning, hierarchical learned pooling, character encoder or task-specific neural attribution model is tested. Chunk pooling preserves token coverage but loses inter-chunk order and attention; original text is represented through tokenizer normalization rather than lossless character encoding. Different encoders also change model width and effective chunk capacity, so their comparison does not isolate architecture alone.

MPNet was introduced after viewing MiniLM results. Phase 6 was likewise an exploratory response to existing scores. Formal preregistration and untouched confirmatory test evidence cannot be claimed retrospectively. Keeping the original results, fixing each new candidate search before its own scoring and refusing ablation test optimization reduce selective reporting, but do not remove this adaptation history.

Finally, article-usage permission remains unresolved in the documented licensing review. Execution instructions are recorded separately from rights-holder confirmation. The report does not turn public availability into permission or claim to settle a statutory exception. No full article text is reproduced here. Distribution of the corpus, model-related artifacts or this project’s materials should remain subject to the documented institutional and rights review.

<!-- pagebreak -->

## 11. Conclusion and future work

### 11.1 Answer to the research question

The strongest supported answer is that the observed attribution performance depends on both representation and evaluation condition, while the source of the predictive signal remains only partially characterized. Explicit stylometry produces the best final results in both experiments: 74.31%/0.7292 accuracy/macro-F1 in A and 68.81%/0.6677 in B. The tested frozen MiniLM and MPNet pipelines are weaker than the lexical baseline. MPNet does not improve MiniLM, so poor performance is not confined to only that first checkpoint within the tested protocol.

Punctuation is the most consistent ablation signal: omitting it loses about 0.08 validation macro-F1 in both conditions. Function words are useful in A but their removal improves B validation, demonstrating that an intuitive feature family need not behave uniformly. The improved B validation subset has no final test score and is not a new best test model. Author-level analysis shows substantial error recovery by stylometry, but persistent confusions and small supports prevent broad claims about individual writers.

These observations suggest that explicit writing-pattern measurements retain useful attribution information. They cannot establish that the classifier has learned style independently of topic. Nor can they demonstrate causal topic dependence, given the different A/B article identities, shared pools and uncontrolled contextual factors. The project answers the operational comparison while leaving the deeper causal question open.

### 11.2 Priorities for a separately designed next study

- Resolve the documented corpus-usage basis and establish what data and derived artifacts may be shared. Preserve the existing lineage and decisions rather than silently replacing uncertain records.
- Collect a larger, balanced sample with article URLs, timestamps and independently reviewed topic/duplicate information. Reserve a genuinely untouched evaluation set before adding further models or feature subsets.
- Predeclare repeated seeds and multiple eligible topic-transfer directions. Analyze dependence between partitions and use uncertainty procedures appropriate to the actual sampling structure.
- Compare matched-content or more carefully controlled topic conditions where feasible. Test entity/topic masking, quotation controls and length controls without selecting their settings against previously observed tests.
- Investigate character-based representations, fixed versus learned chunk aggregation, and task adaptation only as new experiments with clearly recorded capacity, compute and tuning budgets. These are proposals, not results achieved in this project.

The present work is valuable as an auditable comparison and a demonstration of disciplined limits. It establishes reproducible scores and interpretable patterns, while making clear where further evidence would be required.

<!-- pagebreak -->

## 12. References

[1] E. Stamatatos, “A survey of modern authorship attribution methods,” *Journal of the American Society for Information Science and Technology*, vol. 60, no. 3, pp. 538–556, 2009, doi: 10.1002/asi.21001. [Publisher record](https://onlinelibrary.wiley.com/doi/10.1002/asi.21001).

[2] E. Stamatatos, “On the robustness of authorship attribution based on character n-gram features,” *Journal of Law and Policy*, vol. 21, pp. 421–439, 2013. [Author-hosted paper](https://icsdweb.aegean.gr/stamatatos/papers/JLP2013.pdf).

[3] E. Stamatatos, “Authorship attribution using text distortion,” in *Proceedings of EACL 2017, Volume 1: Long Papers*, pp. 1138–1149, 2017. [ACL Anthology](https://aclanthology.org/E17-1107/).

[4] G. Salton and C. Buckley, “Term-weighting approaches in automatic text retrieval,” *Information Processing & Management*, vol. 24, no. 5, pp. 513–523, 1988, doi: 10.1016/0306-4573(88)90021-0. [Publisher record](https://www.sciencedirect.com/science/article/pii/0306457388900210).

[5] T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed. Springer, 2009, doi: 10.1007/978-0-387-84858-7. [Publisher record](https://link.springer.com/book/10.1007/978-0-387-84858-7).

[6] A. Vaswani et al., “Attention is all you need,” arXiv:1706.03762, 2017. [Primary preprint](https://arxiv.org/abs/1706.03762).

[7] N. Reimers and I. Gurevych, “Sentence-BERT: Sentence embeddings using siamese BERT-networks,” in *Proceedings of EMNLP-IJCNLP 2019*, pp. 3982–3992, 2019, doi: 10.18653/v1/D19-1410. [ACL Anthology](https://aclanthology.org/D19-1410/).

[8] W. Wang, F. Wei, L. Dong, H. Bao, N. Yang, and M. Zhou, “MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained Transformers,” arXiv:2002.10957, 2020. [Primary preprint](https://arxiv.org/abs/2002.10957).

[9] K. Song, X. Tan, T. Qin, J. Lu, and T.-Y. Liu, “MPNet: Masked and permuted pre-training for language understanding,” arXiv:2004.09297, 2020. [Primary preprint](https://arxiv.org/abs/2004.09297).

[10] J. Opitz and S. Burst, “Macro F1 and macro F1,” arXiv:1911.03347, 2019. [Primary preprint](https://arxiv.org/abs/1911.03347).

[11] F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” *Journal of Machine Learning Research*, vol. 12, no. 85, pp. 2825–2830, 2011. [Journal record](https://jmlr.org/papers/v12/pedregosa11a.html).

[12] Sentence Transformers, “all-MiniLM-L6-v2,” Hugging Face model card, revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41. Accessed Nov. 14, 2026. [Pinned checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41).

[13] Sentence Transformers, “all-mpnet-base-v2,” Hugging Face model card, revision e8c3b32edf5434bc2275fc9bab85f82640a19130. Accessed Nov. 14, 2026. [Pinned checkpoint](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/tree/e8c3b32edf5434bc2275fc9bab85f82640a19130).

[14] Efstathios, “guardian_authorship,” Hugging Face dataset card, audited revision c597cae2314ea05de6792a5a7d5f1185f639d2a0. [Dataset documentation](https://huggingface.co/datasets/Efstathios/guardian_authorship).

<!-- pagebreak -->

## Appendix A. Full classification reports

### A.1 TF-IDF

Table A1 and Table A2 reproduce all 13 authors’ TF-IDF test precision, recall, F1 and support from the saved predictions. Values are rounded to three decimals for these appendices; the machine-readable source reports retain full precision. Supports match Table 2. Accuracy and macro means are reported in Table 7 and Table 9, rather than inserted as if they were additional authors.

Table A1. TF-IDF classification report, Experiment A.

<!-- table:report_1_A -->
| Author | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Catherine Bennett | 0.296 | 1.000 | 0.457 | 8 |
| George Monbiot | 1.000 | 0.111 | 0.200 | 9 |
| Hugo Young | 0.750 | 0.667 | 0.706 | 9 |
| Jonathan Freedland | 0.333 | 0.300 | 0.316 | 10 |
| Martin Kettle | 0.000 | 0.000 | 0.000 | 10 |
| Mary Riddell | 0.000 | 0.000 | 0.000 | 8 |
| Nick Cohen | 0.833 | 0.556 | 0.667 | 9 |
| Peter Preston | 0.500 | 1.000 | 0.667 | 9 |
| Polly Toynbee | 0.875 | 0.778 | 0.824 | 9 |
| Roy Hattersley | 1.000 | 0.667 | 0.800 | 3 |
| Simon Hoggart | 0.833 | 1.000 | 0.909 | 5 |
| Will Hutton | 0.417 | 1.000 | 0.588 | 10 |
| Zoe Williams | 0.000 | 0.000 | 0.000 | 10 |
<!-- /table:report_1_A -->

Table A2. TF-IDF classification report, Experiment B.

<!-- table:report_1_B -->
| Author | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Catherine Bennett | 0.364 | 1.000 | 0.533 | 8 |
| George Monbiot | 0.400 | 0.222 | 0.286 | 9 |
| Hugo Young | 0.625 | 0.556 | 0.588 | 9 |
| Jonathan Freedland | 0.533 | 0.800 | 0.640 | 10 |
| Martin Kettle | 0.000 | 0.000 | 0.000 | 10 |
| Mary Riddell | 0.000 | 0.000 | 0.000 | 8 |
| Nick Cohen | 0.667 | 0.667 | 0.667 | 9 |
| Peter Preston | 0.500 | 0.889 | 0.640 | 9 |
| Polly Toynbee | 1.000 | 0.444 | 0.615 | 9 |
| Roy Hattersley | 1.000 | 0.667 | 0.800 | 3 |
| Simon Hoggart | 1.000 | 0.800 | 0.889 | 5 |
| Will Hutton | 0.417 | 1.000 | 0.588 | 10 |
| Zoe Williams | 0.000 | 0.000 | 0.000 | 10 |
<!-- /table:report_1_B -->

The full reports keep difficult authors visible instead of presenting only favorable examples. Compare the corresponding error patterns in Figure 7 and the matched-recovery summary in Table 11. These are existing test predictions, not new fitted models or additional test samples.

<!-- pagebreak -->

### A.2 Stylometry

Table A3 and Table A4 give the original full 93-feature model reports. They are not reports for any Phase 6 reduced-feature model. All ablation findings remain validation-only in Table 10.

Table A3. Full stylometric classification report, Experiment A.

<!-- table:report_2_A -->
| Author | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Catherine Bennett | 0.875 | 0.875 | 0.875 | 8 |
| George Monbiot | 0.583 | 0.778 | 0.667 | 9 |
| Hugo Young | 0.583 | 0.778 | 0.667 | 9 |
| Jonathan Freedland | 0.875 | 0.700 | 0.778 | 10 |
| Martin Kettle | 1.000 | 0.300 | 0.462 | 10 |
| Mary Riddell | 0.833 | 0.625 | 0.714 | 8 |
| Nick Cohen | 0.800 | 0.889 | 0.842 | 9 |
| Peter Preston | 0.562 | 1.000 | 0.720 | 9 |
| Polly Toynbee | 0.800 | 0.889 | 0.842 | 9 |
| Roy Hattersley | 0.667 | 0.667 | 0.667 | 3 |
| Simon Hoggart | 0.714 | 1.000 | 0.833 | 5 |
| Will Hutton | 0.909 | 1.000 | 0.952 | 10 |
| Zoe Williams | 1.000 | 0.300 | 0.462 | 10 |
<!-- /table:report_2_A -->

Table A4. Full stylometric classification report, Experiment B.

<!-- table:report_2_B -->
| Author | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Catherine Bennett | 0.727 | 1.000 | 0.842 | 8 |
| George Monbiot | 0.500 | 0.222 | 0.308 | 9 |
| Hugo Young | 0.533 | 0.889 | 0.667 | 9 |
| Jonathan Freedland | 0.545 | 0.600 | 0.571 | 10 |
| Martin Kettle | 0.750 | 0.600 | 0.667 | 10 |
| Mary Riddell | 0.800 | 0.500 | 0.615 | 8 |
| Nick Cohen | 0.556 | 0.556 | 0.556 | 9 |
| Peter Preston | 1.000 | 0.889 | 0.941 | 9 |
| Polly Toynbee | 0.583 | 0.778 | 0.667 | 9 |
| Roy Hattersley | 0.750 | 1.000 | 0.857 | 3 |
| Simon Hoggart | 1.000 | 0.200 | 0.333 | 5 |
| Will Hutton | 0.714 | 1.000 | 0.833 | 10 |
| Zoe Williams | 1.000 | 0.700 | 0.824 | 10 |
<!-- /table:report_2_B -->

For example, high precision and low recall for an author represent a different failure pattern from high recall and lower precision. Figure 5 shows those assignments as confusion counts. Small supports limit the precision of either interpretation.

<!-- pagebreak -->

### A.3 MiniLM

Table A5 and Table A6 retain the original frozen MiniLM results, regardless of the later MPNet outcome. These use 384-dimensional pooled document embeddings and the original validation-selected classifiers.

Table A5. MiniLM classification report, Experiment A.

<!-- table:report_3_A -->
| Author | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Catherine Bennett | 0.571 | 0.500 | 0.533 | 8 |
| George Monbiot | 0.250 | 0.111 | 0.154 | 9 |
| Hugo Young | 0.333 | 0.444 | 0.381 | 9 |
| Jonathan Freedland | 0.200 | 0.200 | 0.200 | 10 |
| Martin Kettle | 0.000 | 0.000 | 0.000 | 10 |
| Mary Riddell | 0.429 | 0.375 | 0.400 | 8 |
| Nick Cohen | 0.571 | 0.444 | 0.500 | 9 |
| Peter Preston | 0.385 | 0.556 | 0.455 | 9 |
| Polly Toynbee | 0.375 | 0.333 | 0.353 | 9 |
| Roy Hattersley | 0.000 | 0.000 | 0.000 | 3 |
| Simon Hoggart | 0.500 | 0.800 | 0.615 | 5 |
| Will Hutton | 0.222 | 0.400 | 0.286 | 10 |
| Zoe Williams | 0.375 | 0.300 | 0.333 | 10 |
<!-- /table:report_3_A -->

Table A6. MiniLM classification report, Experiment B.

<!-- table:report_3_B -->
| Author | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Catherine Bennett | 0.800 | 0.500 | 0.615 | 8 |
| George Monbiot | 0.250 | 0.333 | 0.286 | 9 |
| Hugo Young | 0.364 | 0.444 | 0.400 | 9 |
| Jonathan Freedland | 0.321 | 0.900 | 0.474 | 10 |
| Martin Kettle | 0.500 | 0.400 | 0.444 | 10 |
| Mary Riddell | 0.333 | 0.125 | 0.182 | 8 |
| Nick Cohen | 0.273 | 0.333 | 0.300 | 9 |
| Peter Preston | 0.750 | 0.333 | 0.462 | 9 |
| Polly Toynbee | 0.273 | 0.333 | 0.300 | 9 |
| Roy Hattersley | 0.000 | 0.000 | 0.000 | 3 |
| Simon Hoggart | 1.000 | 0.400 | 0.571 | 5 |
| Will Hutton | 0.375 | 0.300 | 0.333 | 10 |
| Zoe Williams | 0.600 | 0.300 | 0.400 | 10 |
<!-- /table:report_3_B -->

Figure 8 provides the related confusion matrices. The varied author-level results qualify any interpretation based only on the aggregate ranking in Table 7.

<!-- pagebreak -->

### A.4 MPNet exploratory follow-up

Table A7 and Table A8 report all MPNet authors, including zero-scoring classes. Phase 5B was chosen after observing MiniLM tests; retaining both sets of reports documents the follow-up rather than replacing an unfavorable result.

Table A7. MPNet classification report, Experiment A.

<!-- table:report_4_A -->
| Author | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Catherine Bennett | 0.400 | 0.500 | 0.444 | 8 |
| George Monbiot | 0.250 | 0.111 | 0.154 | 9 |
| Hugo Young | 0.417 | 0.556 | 0.476 | 9 |
| Jonathan Freedland | 0.286 | 0.200 | 0.235 | 10 |
| Martin Kettle | 0.167 | 0.100 | 0.125 | 10 |
| Mary Riddell | 0.125 | 0.125 | 0.125 | 8 |
| Nick Cohen | 0.667 | 0.222 | 0.333 | 9 |
| Peter Preston | 0.357 | 0.556 | 0.435 | 9 |
| Polly Toynbee | 0.273 | 0.333 | 0.300 | 9 |
| Roy Hattersley | 0.000 | 0.000 | 0.000 | 3 |
| Simon Hoggart | 0.400 | 0.800 | 0.533 | 5 |
| Will Hutton | 0.231 | 0.300 | 0.261 | 10 |
| Zoe Williams | 0.667 | 0.400 | 0.500 | 10 |
<!-- /table:report_4_A -->

Table A8. MPNet classification report, Experiment B.

<!-- table:report_4_B -->
| Author | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Catherine Bennett | 0.500 | 0.375 | 0.429 | 8 |
| George Monbiot | 0.308 | 0.444 | 0.364 | 9 |
| Hugo Young | 0.091 | 0.111 | 0.100 | 9 |
| Jonathan Freedland | 0.412 | 0.700 | 0.519 | 10 |
| Martin Kettle | 0.136 | 0.300 | 0.188 | 10 |
| Mary Riddell | 0.250 | 0.250 | 0.250 | 8 |
| Nick Cohen | 0.250 | 0.222 | 0.235 | 9 |
| Peter Preston | 0.571 | 0.444 | 0.500 | 9 |
| Polly Toynbee | 0.000 | 0.000 | 0.000 | 9 |
| Roy Hattersley | 0.000 | 0.000 | 0.000 | 3 |
| Simon Hoggart | 0.333 | 0.200 | 0.250 | 5 |
| Will Hutton | 0.429 | 0.300 | 0.353 | 10 |
| Zoe Williams | 1.000 | 0.200 | 0.333 | 10 |
<!-- /table:report_4_B -->

Figure 9 provides the corresponding confusion matrices. These results do not imply that a larger model is intrinsically less suitable for authorship: the specific checkpoint, pretrained objective, chunking and classifier operate together.

<!-- pagebreak -->

## Appendix B. Additional confusion matrices

### B.1 TF-IDF

Figure 7 contains the original TF-IDF predictions as raw confusion counts for A and B. Rows denote true authors, columns predicted authors. The two-letter code key is Table 2; each matrix sums to 109. Empty labels inside cells mean zero rather than a missing observation. A common color scale is used within each method’s A/B pair, and exact cell labels permit comparisons without relying on color intensity alone.

![Figure 7. TF-IDF test confusion counts for the fixed A/B manifests; author codes are defined in Table 2.](figures/figure_07_tfidf_confusions.png)

Read each matrix with Table A1 or Table A2, not as an isolated visual verdict. Off-diagonal entries with a frequent predicted author can lower that author’s precision even when its own articles are recognized reliably. Conversely, an author predicted only a few times can have high precision while most of its articles are missed.

The Hugo Young–Martin Kettle pair in Table 12 is a cross-method descriptive pattern; this figure preserves the specific lexical component of that pattern. No topic masking, article relabeling or lexical model retraining was performed to reduce it.

<!-- pagebreak -->

### B.2 MiniLM

Figure 8 preserves the original MiniLM confusion counts and should be read with Table A5 and Table A6. The neural encoder is frozen; the figures represent Logistic Regression predictions on document embeddings, not a fine-tuned neural author classifier.

![Figure 8. Frozen MiniLM embedding test confusion counts; the original results are preserved alongside the exploratory MPNet follow-up.](figures/figure_08_minilm_confusions.png)

The embedding A/B differences do not establish topic invariance. Different text identities and contextual difficulty remain possible explanations for B’s higher aggregate score. Predicted labels and author support are checked against the original manifests, and matrix counts are independently reconstructed from the saved prediction CSVs.

Every article’s token sequence is covered by the chunking policy, but that safeguard alone cannot ensure an informative author representation. Whole-document coverage and preservation of linguistic style are separate properties. Averaging multiple normalized chunk vectors retains a compact fixed-size summary while discarding order among chunks.

<!-- pagebreak -->

### B.3 MPNet

Figure 9 displays MPNet’s lower-scoring follow-up outcome without modifying or suppressing MiniLM. Compare its counts with Table A7 and Table A8; the reported zeros and asymmetries remain part of the evidence.

![Figure 9. Frozen MPNet embedding test confusion counts; Phase 5B is exploratory and is not an independent confirmation.](figures/figure_09_mpnet_confusions.png)

MPNet increases embedding dimension and changes pretrained architecture and the tokenizer-aware window capacity. Those differences make the experiment useful for checking one alternative checkpoint, but they prevent attributing any score change solely to model size. The result supports a statement about the tested pipelines, not all pretrained encoders.

Comparisons with Figure 5, Figure 7 and Figure 8 retain the same labels and raw-count convention. Color ranges are method-specific pairs, so read the annotated counts when comparing across representations rather than inferring magnitudes from shade alone.

<!-- pagebreak -->

## Appendix C. Reproducibility and artifact audit

### C.1 Exact execution metadata

Table C1 records the actual experiment software versions, not the report renderer’s environment. The two encoder runs use the project-local `.venv_transformer` environment and CPU inference. Document-generation libraries are installed separately under `reports/final/.deps`; they neither retrain models nor upgrade the original experimental environment.

Table C1. Recorded experiment versions and common runtime settings.

<!-- table:versions -->
| Software / run setting | Recorded value |
| --- | --- |
| python | 3.11.4 |
| torch | 2.6.0+cpu |
| transformers | 4.51.3 |
| huggingface-hub | 0.30.2 |
| tokenizers | 0.21.1 |
| safetensors | 0.5.3 |
| numpy | 2.1.3 |
| pandas | 2.2.3 |
| scipy | 1.15.2 |
| scikit-learn | 1.6.1 |
| matplotlib | 3.10.1 |
| Logistic Regression solver | lbfgs; L2; max_iter=2000; tol=0.0001 |
| Random seed | 42 |
| CPU threads | 4 |
| MiniLM / MPNet chunk batch size | 16 / 4 |
<!-- /table:versions -->

The primary article-pool SHA-256 is:

```text
5b482ae667ccb6342a11311cd53419633ced86c33c3e5b3987e9a49d55ac7b3d
```

The Experiment A manifest SHA-256 is:

```text
57a2b03f6bddfc0b49e9528fc2d827528c8adffc54dea8f029bc39001d0e5f6b
```

The Experiment B manifest SHA-256 is:

```text
bb62be1e33ac8e94aff373bdced092db53381616648000308e3874ab0a9eaa7d
```

MiniLM and MPNet revision identifiers appear in Section 5.4; their weight, tokenizer and configuration hashes remain in the original run metadata. The report builder verifies predictions, classifications, ablation values and unchanged inputs, then creates `verification.json` with source and output hashes. Rebuilding the report is distinct from rerunning experiment notebooks: it executes no model-fitting or encoder-inference code.

<!-- pagebreak -->

### C.2 Source map and regeneration boundaries

Table C2 identifies the project artifacts behind the report. Existing `.ipynb` execution outputs and `.py` definitions provide implementation evidence; CSV predictions, classification reports and matrices provide numerical evidence. The report’s generated tables are refreshed from those files. Prose remains editable in `report.md`, with table-refresh markers retained for regeneration.

Table C2. Principal project sources; all remain read-only during report generation.

| Source | Role in this report |
| --- | --- |
| `notebooks/01_dataset_exploration.ipynb` | Initial source, quality and licensing audit; provisional splits are superseded. |
| `notebooks/02_data_preparation.ipynb` and `src/guardian_preparation.py` | Recovery, exclusions, duplicate policy and final manifests. |
| `data/guardian_prepared/PROTOCOL.md` and `summary.json` | Policy, final counts, matched quotas, checks and input hashes. |
| `notebooks/03_tfidf_baseline.ipynb` and `results/tfidf_baseline/` | Vectorizer settings, lexical coefficients and original test predictions. |
| `notebooks/04_stylometric_features.ipynb` and `src/stylometric_features.py` | The 93 definitions, training-only scaling and full-model outputs. |
| `notebooks/05_transformer_embeddings.ipynb` and `src/transformer_embeddings.py` | Frozen MiniLM, complete token coverage, pooling and caching. |
| `notebooks/05b_mpnet_embeddings.ipynb` and `src/mpnet_embeddings.py` | MPNet’s own limits, compatibility adapter and exploratory follow-up. |
| `notebooks/06_scientific_analysis.ipynb` and `results/scientific_analysis/` | Validation ablations, error recovery and coefficient-group summaries. |

The initial audit discussed a provisional standard split with 228/75/78 articles and possible author subsets. Those are not the finalized experimental assignments. Phase 2’s persisted 97/78/109 manifests supersede them. Likewise, the preparation protocol’s historical “no models trained” statement describes that phase at its completion, not the later executed modeling phases. These chronological differences are documented instead of treated as contradictory final scores.

No numerical discrepancy was found between the requested main result table, saved scores, reconstructed confusion matrices and prediction-derived metrics within floating-point tolerance. Values in appendix reports are intentionally rounded to three decimals; main metrics and ablations use four. `qa/metric_verification.csv` records recomputed and stored values with their numerical differences. `qa/page_layout_audit.csv` records PDF page checks, and the README explains regeneration and the Word table-of-contents update.
