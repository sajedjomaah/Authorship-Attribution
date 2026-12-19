# Authorship Attribution: Stylometric Features vs. Embeddings

**Fourth-year NLP project - Advanced: Transformers & Contextual Language Models.** Identify likely authors using stylometric features and embeddings, and examine whether predictions reflect writing style rather than topic.

We compare six configurations on Guardian and Reuters: TF-IDF + LR, 93-feature stylometry + LR, frozen MiniLM + LR, a frozen MiniLM neural head, partial fine-tuning and full fine-tuning. Additional exploratory contributions are content masking, nested learning curves, feature ablations, topic probes, numerical article-level error analysis, formatting sensitivity and paired bootstrap uncertainty.

## Start here

- [Standalone quick-start and corrected replay](docs/REPRODUCTION.md): no private Git metadata; training is explicit and isolated.

- [Final deliverables index](deliverables/corrected/README.md): public eleven-slide presentation and demonstration guide. Personal preparation materials are excluded.
- **Live demonstration:** double-click [demo/Launch_Demo.cmd](demo/Launch_Demo.cmd). It opens a local CPU Streamlit dashboard. [Demo guide](deliverables/corrected/demonstration_guide.md).
- [Official six-configuration results](results/guardian_authorid_v1/six_configuration_comparison.csv).
- [Scientific synthesis](results/guardian_authorid_v1/science/scientific_synthesis.md) and [presentation findings](results/guardian_authorid_v1/science/presentation_findings.md).
- [Current verification scope](docs/FINAL_VERIFICATION.md). Seven historical Guardian notebooks were executed in an isolated clean environment. The original Guardian scientific replay matched protected tables; all 15 original checkpoints were checked, and Reuters fitted-model inference was verified without retraining. See [current verification scope](docs/FINAL_VERIFICATION.md).

## Data and exploration

Both datasets contain English news articles. Labels are exact author-directory names, not topics. The task is closed-set classification among 13 known authors per corpus; the author sets differ.

|Dataset|Original benchmark|Prepared experiment|Train / validation / test|
|---|---|---|---|
|Guardian|444 records,13 authors,5 categories|284 opinion articles,13 authors,3 topics|97 /78 /109 for both A and B|
|Reuters C50|5000 articles,50 authors|1269 articles,13 authors|503 /130 /636|

Guardian [source](https://huggingface.co/datasets/Efstathios/guardian_authorship), pinned dataset revision `c597cae2314ea05de6792a5a7d5f1185f639d2a0`, supports topic-controlled evaluation. Its source audit found 131 files requiring non-UTF-8 decoding,13 truncated records and 8 near-duplicate candidate pairs. Preparation recovered reviewed source text, excluded unsuitable/uncertain records and retained the frozen primary pool. Society is diagnostic-only; Books is not in the primary classification pool. See [audit](audits/guardian/AUDIT_REPORT.md) and [preparation protocol](data/guardian_prepared/PROTOCOL.md).

Reuters [UCI source](https://archive.ics.uci.edu/dataset/217/reuter+50+50), DOI [10.24432/C5DS42](https://doi.org/10.24432/C5DS42), provides a manageable second corpus and more training examples. The deterministic13-author rule ranks usable official-partition coverage, then author name; it was frozen before modelling, not selected by accuracy. Only one author retained complete coverage after reuse review. Full-corpus decisions retained4603 usable records, excluded373 redundant records and quarantined24 records in cross-author/official-partition reuse groups. The selected subset is1269, not a random sample of all 50 authors. See [protocol](data/reuters_prepared/PROTOCOL.md), [provenance](audits/reuters_c50/provenance.json) and [selection policy](data/reuters_prepared/preparation_policy.json).

**Guardian A:** mixed topics, author-stratified allocations with matched per-author split quotas. **Guardian B:** Politics training, UK validation, World testing. A/B share a pool but have different test IDs and overlapping document roles: they are not independent replications. Reuters preserves C50test as test and draws ten validation documents per selected author from C50train; no reliable per-article topic labels are supplied, so no Guardian-style cross-topic claim is made.

Guardian article licensing/usage basis remains unresolved in the existing [review](results/tfidf_baseline/licensing_review.md). Reuters provenance records UCI's CC BY 4.0 designation, requiring attribution and modification notices; cleaning/subset changes are documented. Public availability alone does not establish rights. **Raw and transformed articles are excluded from publication/submission proposals.** Existing local work is retained; the uncertainty has not been resolved by our experiments.

## Methods and leakage prevention

- Preserve genuine prose, punctuation and function words. Remove only confirmed non-editorial identity suffixes using the [deterministic corrected-data protocol](data/guardian_prepared_authorid_v1/PROTOCOL.md): eight articles changed; 276 unchanged. The uncertain Catherine Bennett activity box remains unchanged and disclosed. Original texts and splits are preserved.
- SHA-256 detects identical bytes/text; five-word lexical shingles detect overlap. Reviewed thresholds: Jaccard >= 0.8, or containment >= 0.9 with at least50 shared shingles. These detect lexical reuse, not every paraphrase. Frozen manifests and clean-text hashes preserve document identity.
- Fit vocabularies/scalers on training only. Select LR C from `[0.1,1,10]` on validation macro-F1. Classical ties use accuracy then smallerC; embedding authorship LR uses smallerC. No train+validation refit and no test tuning.
- **TF-IDF + LR:** lowercased unigrams, min_df=2, sublinear TF, smoothed IDF, L2 normalization; retain stop words.
- **Stylometry + LR:**93 features:69 function-word frequencies,12 punctuation measures,2 sentence-length,4 word-length,2 richness and 4 other ratios. [Exact definitions](results/stylometric/feature_descriptions.csv). Training-only StandardScaler; author/topic metadata are never features.
- **Frozen MiniLM + LR:** `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`,384 dimensions. All article tokens are covered once in non-overlapping254-token content chunks plus2 special tokens, total limit256. Attention-mask mean pooling excludes padding and includes special tokens. Normalize chunks, take a content-token-weighted mean, normalize the document. Configuration/text-keyed caches prevent accidental reuse.
- **Neural head:** Linear(384,13),5005 parameters, one cross-entropy loss per article. Frozen mode trains5005 parameters; partial mode trains3,553,933 including the final two Transformer blocks; full mode trains22,570,381. Unused BERT pooler is omitted.
- **Training:** CPU FP32, AdamW, encoderLR2e-5, headLR1e-3, weight decay.01, up to5epochs, patience2, gradient accumulation4 articles, chunk microbatch4. Select validation macro-F1 checkpoint; ties retain earlier epoch. Guardian seed 42; Reuters seeds 42/43/44. All 15 historical neural runs and six matched corrected Guardian runs are retained locally.

Implementation: [classification](src/classification.py), [features](src/stylometric_features.py), [chunking](src/transformer_embeddings.py), [neural model](src/minilm_classifier.py), [training](src/minilm_training.py). Full settings remain in configs and per-run configuration JSON files; chronological plan-status labels in older files do not supersede completed run records.

## Current held-out results

Guardian uses the separately versioned corrected preprocessing benchmark; Reuters is unchanged. All 12 Guardian test-prediction arrays and selected settings match the original benchmark after matched reevaluation. Original results remain untouched.

Cells show **accuracy% /macro-F1**. Guardian neural values use one seed; Reuters neural values are means over three seeds. LR results are one fitted classifier per protocol.

|Configuration|Guardian A|Guardian B|Reuters|
|---|---:|---:|---:|
|TF-IDF + LR|51.38 /.4718|52.29 /.4805|80.35 /.7992|
|Stylometry + LR|74.31 /.7292|68.81 /.6677|50.63 /.5155|
|Frozen MiniLM + LR|33.94 /.3239|38.53 /.3667|74.69 /.7477|
|Frozen MiniLM head|16.51 /.1089|14.68 /.0406|76.05 /.7356|
|Partial MiniLM|22.94 /.1879|31.19 /.2893|75.26 /.7124|
|Full MiniLM|28.44 /.2392|38.53 /.3408|75.68 /.7238|

Reuters neural macro-F1 sample SD: frozen.0132, partial.0210, full.0192. These quantify limited training-seed variability, not finite-test uncertainty. Accuracy measures overall correctness; macro-F1 weights authors equally. Precision, recall, weighted-F1, per-author reports and confusion matrices are saved separately. Historical Guardian MPNet remains preserved but is outside the main six-configuration comparison; no Reuters MPNet was trained.

Exploratory findings after official test inspection:

- Masking raises Guardian A MiniLM + LR accuracy33.94% -> 66.06%; Guardian B stylometry remains68.81%. Reuters TF-IDF falls80.35% -> 56.76%. Placeholders alter raw stylometry; the matched83-feature structural negative control is invariant by construction.
- Guardian topic accuracy: MiniLM77.98%, TF-IDF69.72%, stylometry32.11%, majority44.95%. Accessible topic information does not establish authorship-model reliance.
- Reuters function-word/punctuation ablation validation macro-F1 losses:.0931/.0714. Corrected Guardian B removing function words instead improves validation macro-F1 by.1230.
- Nested Reuters training counts119/249/373/503 show nonmonotonic learning curves. The full-data result is reused once, not duplicated as three measurements.
- Full-minus-frozen Reuters neural mean macro-F1 is-0.0118, paired conditional95%CI[-0.0328,.0102]. No mean improvement was demonstrated for the tested fine-tuning setup. Historical training actions averaged about 16/848/1746 seconds for frozen/partial/full, excluding prior cached encoder inference. Measured per-run peak memory and runtimes are in [run_summary.csv](results/reuters_neural/run_summary.csv).

**Conclusion:** multiple lexical and stylistic signals are predictive; usefulness depends on representation, corpus and protocol. High accuracy does not demonstrate pure style recognition. Small Guardian training samples, imbalance, different author populations, imperfect masking, limited seeds, editorial/topic confounding and repeated test inspection constrain inference. Editorial standardization and semantic emphasis remain hypotheses. Bootstrap intervals are conditional on observed models/documents, not universal guarantees.

## Reproduction and CPU demonstration

Python3.11, tested on Windows with CPU Torch2.6.0, Transformers4.51.3, NumPy2.1.3, pandas2.2.3, scikit-learn1.6.1. From the repository root:

```powershell
py -3.11 -m venv .venv_reuters
.\.venv_reuters\Scripts\python.exe -m pip install -r requirements/reuters_cpu.txt
.\.venv_reuters\Scripts\python.exe -m pip install -r requirements/scientific_analysis.txt
.\.venv_reuters\Scripts\python.exe -m pip install --no-deps --target demo/local/ui_deps -r requirements/demo_ui.txt
.\.venv_reuters\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv_reuters\Scripts\python.exe -B demo/start_dashboard.py
```

Or double-click `demo/Launch_Demo.cmd` in the prepared local project. The dashboard supports datasets, protocols, models, local/synthetic input, deterministic held-out examples, comparison, top-three uncalibrated scores and stylometric measurements. Saved-output fallback requires no article bodies or weights; no absent scores are invented. See [verification](demo/verification.json).

Acquire authorized Guardian source files matching the recorded pinned revision/archive hash; follow the preparation protocol and audit rather than substituting texts. Reuters acquisition/preparation is documented in [Phase2B](docs/REUTERS_PHASE_2B.md); `python -B scripts/prepare_reuters.py --download` belongs only in an isolated reproduction workspace. Keep manifests unchanged.

Acquire the pinned MiniLM revision from [Hugging Face](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41) into `models/transformer_embeddings/<revision>/`, including safetensors, config, tokenizer and pooling files. Use `huggingface_hub.snapshot_download(repo_id='sentence-transformers/all-MiniLM-L6-v2', revision='<exact revision above>', local_dir='<model directory>')`, then verify the recorded artifact hashes. Official fine-tuned weights are local-only. Their reproduction uses preserved training commands/configurations, not fresh inference downloads. The current Guardian demo loads separately exported corrected fitted LR objects; TF-IDF now also supports live input. Historical fitted-object limitations remain documented in the original artifacts.

Notebook 15 reviews the completed corrected benchmark without fitting. Notebooks 01-14 remain historical evidence. Notebook order:01-02 data/audit; 03 TF-IDF; 04 stylometry; 05 frozen MiniLM; 05b historicalMPNet(optional); 06 historicalanalysis; 07-11 preparation/neural coordination; 12-14 approved scientific-review notebooks. The repository map below lists actual filenames. Training notebooks write results: run them only in an isolated workspace. Read-only review notebooks12-14 read completed outputs. Core explicit neural commands:

```powershell
# Plan only: safe in this research workspace
python -B scripts/run_minilm.py --protocol reuters --mode frozen --seed 42
# Reproduction ONLY in an isolated copy with separately obtained inputs:
python -B scripts/run_minilm.py --protocol reuters --mode full --seed 42 --train --output-root reproduction_runs
python -B scripts/run_minilm.py --evaluate-test reproduction_runs/reuters/official/full/seed_42
# Headless notebook execution uses a non-GUI plotting backend
$env:MPLBACKEND="Agg"
python -B scripts/execute_dataset_notebook.py notebooks/03_tfidf_baseline.ipynb
# Scientific protocol plan; --execute is only for a fresh isolated output workspace
python -B scripts/run_scientific_analysis_phase3.py
```

For scientific reproduction obtain the pinned NLTK resources `averaged_perceptron_tagger_eng` and `punkt_tab` in `results/scientific_analysis_phase3/local/nltk_data`, and verify every protocol resource hash before execution. Existing scientific outputs are protected against blind reruns. See [current verification guide](docs/FINAL_VERIFICATION.md) for chronological hash and fresh-output handling; do not weaken provenance guards.

A regular CPU suffices for inference; Transformer inference needs pinned weights and several hundred MiB beyond Python. Recorded neural training peaks, software versions and limits remain authoritative; no minimum RAM guarantee is claimed. Cached LR runs are much cheaper than repeated encoder training. Full official neural replay is intentionally not part of the live demo.

## Repository map and publication scope

```text
audits/                    source audits, metadata, exploration
 data/{guardian,reuters}_prepared/  protocols,labels,manifests; local texts ignored
src/                       preparation,features,classification,Transformer and analysis functions
configs/                   frozen experiment protocols
notebooks/                 historical workflow plus 15_corrected_guardian_benchmark.ipynb
scripts/                   explicit execution,verification,deliverable builders
results/                   official baselines,15 neural runs,scientific diagnostics
docs/final_packaging/      cleanup manifest, preservation checks and handoff
requirements/              scientific and UI dependency records
tests/                     regression and inference checks
demo/                      local Streamlit app,Windows launchers,saved-output fallback
deliverables/corrected/        main/backup decks,speech,Q&A,rubric,Phase5 checklist
```

The complete local research project includes all 15 historical checkpoints, six corrected Guardian checkpoints, caches and article pools. Proposed GitHub/submission inventories exclude article bodies, large weights, caches, environments, temporary files and duplicate report binaries, while retaining code, configs, manifests, numerical evidence and essential figures. No final ZIP has been built and nothing has been pushed in this phase.

Current verification and reproduction details: [docs/FINAL_VERIFICATION.md](docs/FINAL_VERIFICATION.md). The local publication candidate descends from the existing public history and excludes personal preparation materials. No archive, push or submission is performed.

## AI assistance and responsibility

ChatGPT assisted with planning, explanations and scientific framing; Codex assisted with implementation, execution, debugging, verification and deliverable preparation. This is meaningful assistance and is disclosed rather than presented as entirely independent student authorship. Saved real predictions support numerical claims; no experimental metrics were fabricated. Claude assistance with the teammate-designed slides and speech is disclosed in the final deck. The students must review the implementation and identity information, rehearse the private speech within five minutes, and be able to explain the code, decisions and limitations. No grades or complete style/topic separation are guaranteed.
