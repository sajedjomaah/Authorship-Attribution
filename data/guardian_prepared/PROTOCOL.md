# Task 02: proposed data preparation and experimental protocols

Recommendation: **CONDITIONAL GO for exploratory comparison; stop for review before modeling.**

Primary notebook: `notebooks/02_data_preparation.ipynb`. Policy version: `02-v1`.
The cached source archive SHA-256 is `8bb1130a697ee5943bcb6e24989aa477341a8ce1b9e057955cf010b27e8a9d06`. No download was needed.

## Source preservation and recovery

All 444 original article files remain intact in the original ZIP. The file inventory is checked against Task 01; archive hashes are verified before and after preparation.
Decode valid UTF-8 strictly, otherwise decode Windows-1252 strictly. Both paths must round-trip exactly to the source bytes. Observed invalid UTF-8 bytes (pound signs and legacy punctuation) support this fallback, but do not prove the historical encoding. See `diagnostics/legacy_byte_evidence.csv` and per-file encoding decisions. Use all lines and normalize only CRLF/CR to LF. Do not lowercase, strip punctuation, correct spelling, or apply duplicate-detection normalization to model texts.

Recovered 13 files previously truncated by first-line loading. Encoding counts: {'utf-8': 313, 'cp1252': 131}. Internal SUB characters cannot be reconstructed reliably; 45 files have unresolved controls, including 39 opinion records. Quarantine them from primary modeling rather than guess missing letters. Recovery is deterministic, not proof of pristine original articles. This conservative selection can itself alter author/topic distributions.

## Duplicate decisions and exclusions

The 8 audited/recovered candidate pairs were individually assessed using full-text token alignment and textual differences. The decisions are persisted in `diagnostics/duplicate_reviews.csv`. Hoggart's Society/UK repeat, Young's Politics/Society variants, and Bennett's UK/World composite are confirmed reuse risks; all members of their cross-topic groups are quarantined without deciding a correct topic. Within-topic repeats/variants use the first lexicographic eligible path; corrupt copies are never promoted merely to retain a duplicate group. Newly discovered unresolved candidates would be quarantined pending review.

This run's mutually exclusive combined decision counts:

| Combined record decision | Records |
|---|---:|
| excluded_genre_books | 57 |
| excluded_genre_books;quarantine_unrecoverable_character | 6 |
| excluded_redundant_same_topic_copy | 2 |
| quarantine_ambiguous_duplicate_group | 7 |
| quarantine_unrecoverable_character | 37 |
| quarantine_unrecoverable_character;excluded_redundant_same_topic_copy | 2 |
| retained_clean_opinion | 333 |

Multiple reasons on one record are retained in a single ledger entry. The ledger also records primary inclusion and why clean Society records are outside the primary protocol. No originals were deleted or relabeled. Clean opinion pool: **333** records across Politics, Society, UK, World; counts: {'World': 109, 'Politics': 97, 'UK': 78, 'Society': 49}.

## Author eligibility and the ten-author candidate

The requested candidate specifies topics but no ten-author list. All **13** authors pass the explicit exploratory floor of at least 3 clean records per required topic. Exactly ten is not justified by these metadata. A stricter floor of five leaves **7**, not ten: catherinebennett, hugoyoung, jonathanfreedland, maryriddell, peterpreston, pollytoynbee, simonhoggart. That subset is diagnostic only; no alternative subset was chosen using classifier performance. Three is a pragmatic coverage floor, not a statistical adequacy guarantee; at least one test class has very small support. Author support is:

| Author | Politics / train | UK / validation | World / test |
|---|---:|---:|---:|
| catherinebennett | 10 | 9 | 8 |
| georgemonbiot | 6 | 3 | 9 |
| hugoyoung | 7 | 5 | 9 |
| jonathanfreedland | 8 | 10 | 10 |
| martinkettle | 5 | 3 | 10 |
| maryriddell | 5 | 8 | 8 |
| nickcohen | 8 | 4 | 9 |
| peterpreston | 10 | 9 | 9 |
| pollytoynbee | 8 | 5 | 9 |
| royhattersley | 8 | 7 | 3 |
| simonhoggart | 8 | 5 | 5 |
| willhutton | 10 | 4 | 10 |
| zoewilliams | 4 | 6 | 10 |

## Proposed primary experiments

**Shared document pool:** 284 eligible Politics/UK/World documents, using the same authors and records in both experiments. Books is excluded as a different genre. The 49 clean Society records remain available for a separately specified extension and are not mixed into A alone. Final authors: catherinebennett, georgemonbiot, hugoyoung, jonathanfreedland, martinkettle, maryriddell, nickcohen, peterpreston, pollytoynbee, royhattersley, simonhoggart, willhutton, zoewilliams.

**B:** Politics training (**97**), UK validation (**78**), World test (**109**). All candidate authors occur in all splits; topics are disjoint. UK is used for future tuning; World is reserved for final evaluation. Label metadata was inspected solely for coverage and quality. No classifier or test-performance results exist.

**A:** author-stratified random permutation at seed 42, using B's exact per-author split quotas. Total train/validation/test sizes are also **97 / 78 / 109**. This intentionally replaces a default 60/20/20 split so sample quantity and label priors match without wasting data. A is mixed-topic and not topic-stratified; inspect `diagnostics/A_author_topic_split_counts.csv`. Some author/topic cells can be absent in a random split. Conventional 60/20/20 on this pool would produce a different training size and is not the primary comparison.

Training quantity is matched exactly by author; content, topic proportions, text lengths, and unknown time effects are not matched. A and B do not use identical test articles and are not independent datasets. Do not tune against repeated World results, including indirectly via overlapping A documents; specify both models and hyperparameter search spaces before either final test evaluation. Use each experiment's validation split and keep its test untouched until the joint analysis. A-to-B differences alone cannot establish a causal measure of topic reliance.

## Integrity and future reuse

All assertions passed: original archive unchanged; identical A/B pools; one assignment per document; identical author-level split sizes; candidate support in all splits; no retained unresolved controls/replacement characters; **zero detected duplicate candidate pairs or raw/recovered-normalized duplicate groups crossing splits**; B topics disjoint. Lexical checks are exhaustive at the stated thresholds, but cannot exclude all paraphrases, shared events, quotations, or Transformer pretraining exposure. Raw-hash isolation follows from deterministic recovery; recovered and normalized hash isolation is asserted directly.

Future models must load `local/primary_document_pool.jsonl` and join their experiment manifest by `record_id`, verifying `clean_sha256`. Manifests are `manifests/experiment_A.csv` and `manifests/experiment_B.csv`; their hashes and the pool hash are in `summary.json`. Full recovered records are saved locally in `local/recovered_records.jsonl`; metadata and exclusion diagnostics remain reviewable separately. Never split chunks independently. Learn vocabulary, scaling, feature selection, and classifiers only from training data. Raw lengths are Unicode/whitespace counts, not model token counts.

## Reproduction and limitations

Run the notebook top to bottom, or `python scripts/execute_dataset_notebook.py notebooks/02_data_preparation.ipynb`. The original audit requirements contain the installed versions; `summary.json` records the preparation runtime and code hash. The machine-readable policy is `preprocessing_policy.json`. Re-running with unchanged inputs/code/environment should preserve manifest and pool hashes.

Missing article URLs, exact timestamps, documented encoding, editorial histories, and uncertain topic provenance limit the design. Sparsity, class/topic imbalance, quarantine selection bias, overlapping experiment pools, and one random seed limit generalization and precise per-author claims. Plan macro-F1, balanced accuracy, per-author support, and uncertainty reporting before training; additional seeds must be predeclared and must not drive test-based selection.

The corpus article license remains unresolved from Task 01. Public access is not a redistribution or model-training grant. Text artifacts are ignored locally; confirm permitted use before training or sharing them. No model training, README edits, commits, or pushes were performed. **Stop after this phase for review.**
