# Guardian authorship dataset audit

The primary submission and demonstration entry point is `notebooks/01_dataset_exploration.ipynb`. It contains the explanations, executed tables and figures, and split-integrity assertions. Reusable audit functions live in `src/guardian_audit.py`; `scripts/audit_guardian.py` remains an optional command-line wrapper. Run the notebook top to bottom in Jupyter, or use `python scripts/execute_dataset_notebook.py` with IPython installed to capture actual outputs without a kernel server. The notebook defaults to the local snapshot; its `DOWNLOAD` flag explicitly enables network retrieval.

Recommendation: **CONDITIONAL GO** for a small university comparison, after resolving decoding, duplicate handling, split eligibility, and usage rights. The supplied splits should not be used unchanged. No classifiers were trained; no records were deleted.

## Source and scope

Inspected 12 November 2026. Hugging Face repository: [Efstathios/guardian_authorship](https://huggingface.co/datasets/Efstathios/guardian_authorship), pinned commit `c597cae2314ea05de6792a5a7d5f1185f639d2a0`. The public loader links a Dropbox archive (3,100,749 bytes). It was downloaded without authentication or bypassing restrictions. SHA-256 hashes, runtime versions, and execution time are recorded in `summary.json`; the upstream metadata, card, loader, and archive are cached locally under ignored `source/`.

The loader was parsed as data, never executed. Its 16 configurations reuse one corpus: `cross_topic_1`–`cross_topic_12` and `cross_genre_1`–`cross_genre_4`. These are alternate partitions, not independent datasets; concatenating configurations duplicates documents. There is no dedicated random standard configuration. The viewer is disabled because the repository uses a Python loading script.

The original [Stamatatos 2013 paper](https://icsdweb.aegean.gr/stamatatos/papers/JLP2013.pdf) describes Guardian API collection, main-body extraction, removal of titles/bylines/dates/tags, and publication during 1999–2009. Its Table 1 describes a larger 1,004-document corpus. This downloaded benchmark is a capped subset, with at most ten articles per author/category, not that complete corpus. The partition recipes follow Tables 4–5 of [Stamatatos 2017](https://aclanthology.org/E17-1107/). The precise historical selection of files and independent article-level source verification remain uncertain.

## Structure and coverage

There are **444 file records, 13 authors, 5 category labels**, comprising **381 opinion articles** and **63 book reviews**. Genre is inferred from category and the papers; it is not a separate Hugging Face feature. `Books` denotes a genre rather than a comparable topical partition. The exposed schema is `article` (string), `author` (13-class label), `topic` (5-class label). Stable file paths are retained in our manifests; article URLs, publication dates, fine-grained tags, and editorial histories are unavailable in these features.

| Author | Politics | Society | UK | World | Books |
|---|---:|---:|---:|---:|---:|
| Catherine Bennett | 10 | 4 | 10 | 10 | 10 |
| George Monbiot | 6 | 3 | 3 | 10 | 0 |
| Hugo Young | 8 | 6 | 5 | 10 | 3 |
| Jonathan Freedland | 9 | 1 | 10 | 10 | 2 |
| Martin Kettle | 7 | 0 | 3 | 10 | 2 |
| Mary Riddell | 8 | 10 | 10 | 10 | 4 |
| Nick Cohen | 10 | 2 | 7 | 9 | 5 |
| Peter Preston | 10 | 1 | 10 | 10 | 10 |
| Polly Toynbee | 10 | 10 | 5 | 10 | 4 |
| Roy Hattersley | 10 | 4 | 10 | 3 | 10 |
| Simon Hoggart | 10 | 5 | 6 | 5 | 2 |
| Will Hutton | 10 | 6 | 5 | 10 | 7 |
| Zoe Williams | 4 | 10 | 6 | 10 | 4 |
| Total | 112 | 62 | 90 | 117 | 63 |

Two cells are empty; **19 of 65 cells contain fewer than five records**, including those zeros. The threshold of five is an audit flag, not a statistical adequacy guarantee. Society is especially sparse: Freedland and Preston each have one article, Cohen two, Monbiot three. See `tables/underrepresented_cells.csv` and the count heatmap.

## Text lengths and data quality

Words are whitespace-delimited units, not Transformer tokens; characters are Python Unicode code points including whitespace. The primary view intentionally reproduces the loader's UTF-8 `errors='ignore'` and first-line behavior.

| Statistic | Loader words | Loader characters | Full-file words | Full-file characters |
|---|---:|---:|---:|---:|
| Mean | 1,036.27 | 6,152.73 | 1,051.57 | 6,244.44 |
| Standard deviation | 401.24 | 2,356.03 | 383.72 | 2,252.34 |
| Minimum | 7 | 39 | 102 | 674 |
| 25th percentile | 819.25 | 4,802.75 | 823.75 | 4,841.75 |
| Median | 1,132 | 6,699.5 | 1,138.5 | 6,751.5 |
| 75th percentile | 1,194 | 7,131.25 | 1,195 | 7,144.5 |
| Maximum | 4,484 | 25,810 | 4,484 | 25,810 |

The full-file view still uses the loader's lossy decoding, so it is not a verified encoding repair. There are **zero empty loader texts**, **13 multiline files with nonwhitespace content discarded by the loader**, and **131 files failing strict UTF-8 decoding**. Observed problematic bytes include pound signs and punctuation consistent with a legacy encoding; the original encoding is not documented. Do not blindly assume all files are Windows-1252. Preserve raw bytes, inspect affected files, then adopt and document a consistent decoding policy before extracting stylometric features. Seven-word and similar truncated samples are loading defects, not necessarily short source articles.

Exact loader-text hashes identify **3 duplicate groups / 6 records**. NFKC, casefolding, and whitespace normalization identify **3 groups / 7 records**, including a Society–UK repeat for Simon Hoggart. Exhaustive comparison of all pairs uses word 5-shingle Jaccard >=0.80, or containment >=0.90 with at least 50 shared shingles. The loader view flags **8 pairs**, including exact/normalized matches; these are overlapping counts, not eight additional duplicates. Cross-topic examples include Hugo Young Politics–Society, Hoggart Society–UK, and Catherine Bennett UK–World (complete containment of the shorter shingle set). See pair tables for paths and scores; full-file candidates are checked separately.

These checks detect substantial lexical reuse, not all paraphrases, shared events, quotations, or syndicated revisions. No record was deleted or relabeled. Manual review is still needed for candidate clusters, author self-identification, boilerplate, and any residual attribution cues. Missing URLs/dates prevent a complete temporal, provenance, or event-level leakage audit. Pretraining exposure of these public historic articles cannot be ruled out for Transformer encoders.

## Experiment design and feasibility

**Experiment A: feasible after review.** A provisional seed-42, approximately 60/20/20 author-stratified split is saved in `tables/standard_split_provisional.csv`. It uses the same 381 opinion records as Experiment B, retaining all records and keeping connected duplicate/near-duplicate candidates together across topic labels. It is not topic-stratified and is not a finalized research split. Check its per-author and topic balance after settling decoding and candidate decisions. Small cells prevent exact author-by-topic proportional allocation. Split documents before chunking; keep all chunks of a document and all duplicate clusters together. Fit TF-IDF, scaling, feature selection, and classifiers on training data only.

**Experiment B: feasible with explicit corrections.** Each cross-topic recipe trains on one topic, validates on a different topic, and tests on the other two; Books is excluded. Split sizes and per-author counts for all 16 recipes are saved in `summary.json` and `tables/provided_split_author_counts.csv`. For example, cross_topic_1 is 112/62/207. All 12 cross-topic recipes contain cross-split duplicate candidates (2–4 flagged pairs per recipe in the loader view). Topic separation alone is therefore insufficient.

Six recipes have the same author set across all three splits: cross_topic_2, 3, 7, 9, 10, 12. In the others, Martin Kettle is absent from Society. Training on Society leaves a test candidate unseen during training; using Society for validation omits that class from tuning. All cross-genre recipes also miss George Monbiot in Books training. For a consistent 12-recipe closed-set comparison, use the intersection of authors with support in every opinion topic (12 authors, excluding Kettle), and apply the same eligibility rule to A. Alternatively predeclare only eligible recipes, explaining their different scope. Eligibility alone does not fix leakage or sparse support.

For strict topic holdouts, duplicate clusters spanning topics cannot be assigned wholesale to one split without breaking the holdout. Manually adjudicate topic/source identity or predeclare cluster quarantine from that experimental run; retain originals and document every exclusion in a derived manifest. No such exclusions have been applied here. Recheck candidate support afterwards. Repeated recipes reuse documents and are correlated; avoid treating their scores as independent trials or repeatedly tuning against held-out tests.

All three proposed approaches are computationally feasible with regularized classical classifiers and **frozen** pretrained embeddings. The sample size supports an exploratory benchmark, with considerable uncertainty for sparse authors/topics; it does not justify strong general claims. Use identical manifests across methods, macro-F1, balanced accuracy, per-author results, and uncertainty estimates. Specify a common document/chunk aggregation policy for long articles: a 512-token encoder will often truncate them, but tokenizer-specific lengths have not been measured because no encoder was selected. Avoid interpreting an A-to-B performance drop as proof of topic-only learning: training size, label priors, temporal variation, and topic overlap also change. Add matched training-size comparisons and topic/entity ablations before making causal claims.

The completed standard manifest contains **228 train / 75 validation / 78 test** records, with all 13 current authors in each split. Full-file lexical comparison also flags eight pairs. Verification confirmed unique document assignments in all 16 provided configurations and no flagged candidate cluster spanning the provisional standard splits. This manifest must be regenerated if the recommended 12-author eligibility rule is adopted.

## Licensing and reproduction

The card labels the dataset license **unknown**; its licensing section supplies no grant. No license/readme file was found inside the archive. Apache-2.0 in the loading script licenses the code, not the newspaper articles. Public download availability does not establish permission to redistribute or train on the text. Guardian [licensing guidance](https://licensing.theguardian.com/frequently-asked-questions) describes conditional academic reproduction permissions; it does not establish a license for this corpus. Confirm permitted research/model use and redistribution with your university and the rights holder/curator before proceeding. This is an unresolved permission question, not a finding that the dataset is prohibited. Raw downloads are ignored locally and should not be published with project code.

From the project root, using Python 3.11:

```powershell
# Optional: create an isolated environment and install the recorded dependencies.
python -m venv .venv
.venv\Scripts\python -m pip install -r audits/guardian/requirements.txt
.venv\Scripts\python scripts/audit_guardian.py --download
# Re-run without network using the local snapshot:
.venv\Scripts\python scripts/audit_guardian.py
```

The downloader requests the public archive URL extracted from the pinned script. An unavailable, gated, or denied URL should be reported, not bypassed. The Dropbox content is not itself immutable; compare the new archive SHA-256 against the supplied `summary.json` before accepting a fresh run. Outputs include record-level metadata, archive inventory, duplicate evidence, all provided split manifests, length statistics by author/topic/genre, and three PNG figures. Exact dependency versions are in `requirements.txt`; no installation was needed for this audit. The original project README was left unchanged.
