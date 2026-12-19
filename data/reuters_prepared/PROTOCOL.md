# Reuters13 preparation and fixed experimental protocol

Status: **prepared; no official model training**. Policy: `reuters-2b-v1`; seed 42.
This is a separate experiment. Preserve all historical Guardian artifacts and results.

## Author selection, fixed without model evaluation

The machine-readable rule in `preparation_policy.json` was written before any model evaluation.
Prefer 50 usable original-training and 50 usable original-test records, then case-sensitive
lexicographic author name. If fewer than 13 qualify, fill by descending minimum usable
partition count, descending total usable count, then name; require at least 20 records in each.
Only one author has complete usable coverage. See the 50-author audit-only eligibility table.
No author was selected by classification difficulty, feature statistics, accuracy or macro-F1.

## Text and reuse decisions

Original ZIP immutable; full articles decoded strictly with byte round-trip verification.
Normalize newline encodings, decode explicit HTML entities and remove reviewed contact/byline
lines or suffixes. Preserve genuine prose, case, punctuation and paragraph separators.
See the source audit report, transformation ledger and decision table for every change/exclusion.
Use unchanged Guardian 5-shingle thresholds: Jaccard >=0.8, or containment >=0.9 and >=50 shared
shingles. Exact sparse counting avoids the cost of 12,497,500 Python set-pair comparisons.
Quarantine all cross-author/cross-official-partition reuse groups; retain one lexicographic
usable representative within an author/partition. Never move or relabel an official test article.

## Fixed splits

From sorted IDs for each selected author, permute the retained C50train records using a
single NumPy default_rng(42), processing authors lexicographically. First 10 per author become
validation; the rest become training. Retained C50test records remain test.
Target 520/130/650 is adjusted to **503 training / 130 validation / 636 test = 1269 articles**
after conservative exclusions. No synthetic or duplicate samples fill the difference.
Two independent allocations match exactly; subsequent process reruns must preserve hashes.

| Author | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| JaneMacartney | 38 | 10 | 49 |
| JimGilchrist | 39 | 10 | 50 |
| KarlPenhaul | 38 | 10 | 50 |
| KevinDrawbaugh | 39 | 10 | 48 |
| LydiaZajc | 38 | 10 | 49 |
| LynnleyBrowning | 38 | 10 | 48 |
| MatthewBunce | 40 | 10 | 50 |
| MureDickie | 39 | 10 | 48 |
| PeterHumphrey | 40 | 10 | 48 |
| ScottHillis | 38 | 10 | 48 |
| SimonCowell | 39 | 10 | 50 |
| TanEeLyn | 39 | 10 | 50 |
| TimFarrand | 38 | 10 | 48 |

## Integrity and loading

Manifest: `manifests/reuters_13.csv`.
Text pool (local-only): `local/primary_document_pool.jsonl`.
Stable ID: original archive path. Author labels retain exact directory spelling.
`author_labels.json` maps sorted author names to 0?12 for the future classification head.
Manifest/pool hashes, preparation source hash and policy hash are recorded in `summary.json`.
Join by record_id using `src.experiment_data.attach_texts`; verify clean_sha256 and preserve order.
Use only article text or its derived numerical representation as X, and author as y.
Never include record IDs, original partition, file hashes or author metadata as model features.

Checks: unique assignments; all 13 authors in every split; exactly 10 validation articles per
author; official partition isolation; matching text hashes; no exact/normalized/reuse groups
cross splits; no retained detected near-duplicate pairs. The independently reloaded selected
pool is checked again by the new regression tests. Split articles before Transformer chunking.

## Future training and learning curves (not executed)

Six configurations only: TF-IDF-LR, stylometry-LR, frozen MiniLM-LR, frozen MiniLM head,
partial MiniLM (last two blocks), full MiniLM. No Reuters MPNet. Detailed fixed candidates,
seeds, preprocessing and neural settings are in `configs/reuters_experiments.json` and
`docs/REUTERS_PHASE_2B.md`. Fit vocabulary/scaling/classifiers on training only. Select C and
neural checkpoints on validation macro-F1 only; evaluate the official test partition only after
settings are fixed. All independent neural runs start from the pinned pretrained checkpoint.

Use 254 article tokens plus two special tokens per MiniLM chunk. Cover every token, masked
mean pool and normalize each chunk, token-weight the document mean and normalize it. One
linear 384-to-13 head, one cross-entropy loss per article, not one independently weighted loss
per chunk. Recompute encoder outputs after weights change. Never select a seed on test scores.

Proposed nested learning-curve budgets: 10, 20, 30 and all training articles per author
(130, 260, 390 and 503 total). Keep validation 130 and test 636 fixed; use prefixes of a fixed
per-author training permutation. No learning-curve experiment has been executed.

Guardian remains the topic-holdout benchmark. Reuters has no fabricated topic labels or
cross-topic scenario. Cross-dataset differences also change authors/domain/article properties,
so they cannot be attributed exclusively to more training data. Reuse exclusions and contact
removal can alter sample composition and do not establish pure writing-style signals.

Reproduce with `python -B scripts/prepare_reuters.py` in the isolated environment. Add
`--download` only when acquiring the official reviewed archive. Do not regenerate Guardian.
Raw and cleaned article bodies remain ignored locally; UCI attribution/license details are
recorded in `audits/reuters_c50/provenance.json` and the Phase 2B guide.
