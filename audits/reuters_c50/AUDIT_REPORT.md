# Reuters C50 source audit ? preparation only

Source: [https://archive.ics.uci.edu/dataset/217/reuter+50+50](https://archive.ics.uci.edu/dataset/217/reuter+50+50). Downloaded UTC: 2026-12-18T21:32:04.774529+00:00.
Archive: 8194031 bytes; SHA-256 `d1de4af0f439c9ffd097dc30ea15fb22cb015e1cbfde986bb5da0622904dbd0d`. ZIP CRC passed.
The original archive is preserved under ignored `source/`; raw files are never changed.
UCI publishes CC BY 4.0; retain dataset citation, license link and modification notices.
See `docs/REUTERS_PHASE_2B.md` for attribution, scope and reproduction commands.

## Original corpus, independently inspected

- 5000 articles, 50 author-directory labels; 2500 C50train and 2500 C50test.
- Exactly 50 original articles per author per partition: 100 per author, balanced.
- All 5000 files contain ASCII-only bytes and decode strictly as UTF-8 without loss.
- No empty files, invalid controls, replacement characters, malformed names or HTML tags.
- Mean original length 505.66 whitespace words; median 510;
  range 51?1499. Full statistics are in `tables/`.
- Reporter names in 33 documents, email addresses in 34, explicit HTML entities in 926.
  Reporter and contact metadata are attribution shortcuts, not writing-style evidence.
- Plain-text archive files contain no per-document topic labels, timestamps or byline fields.
  Author labels come from directories; independent historical byline verification is unavailable.
  UCI describes CCAT selection, but this cannot be treated as verified article-level topic labels.

## Conservative cleanup

Decode strictly and normalize CRLF/CR to LF; retain full articles and paragraph separators.
Remove reviewed whole contact lines or suffixes (including inline contacts), while retaining
preceding prose and trailing currency notes. Decode explicit, semicolon-terminated standard
HTML entities. Preserve casing, punctuation, function words, vocabulary and paragraph structure.
Do not delete ordinary 'By contrast' sentences, Reuters quotations, or genuine references to
newsrooms/statistical bureaux. Generic newsroom-word searches were inspected separately;
remaining ordinary bureau/newsroom references are prose, not automatic deletion targets.

Changed 3250 lines in 1857 source documents. The public
transformation ledger contains record ID, line number, reasons and original/replacement hashes;
exact changed lines are local-only. No direct full author names or email addresses remain after
cleaning. The source ZIP plus the exact local ledger preserve the original-to-derived lineage.
A synthetic regression caught an overly broad initial suffix rule; it was corrected before
finalizing these artifacts. A reviewed footer without a leading dash is handled explicitly.

## Duplicate and overlapping-story audit

No raw-byte or cleaned-string SHA-256 duplicates were found. Normalized hashes identify
40 records in 20 groups. Word 5-shingles use NFKC/casefolding only for duplicate detection.
Thresholds exactly match Guardian: Jaccard >=0.80 OR containment >=0.90 with >=50 shared shingles.
The sparse implementation counts intersections exactly, with no approximate candidate loss;
it agrees with the unchanged Guardian reference on synthetic cases and 80 real source records.

Recovered texts flag 390 pairs; cleaned texts flag
391 pairs. Their union includes 11
cross-official-partition pairs and 1 cross-author pair.
Hash identity confirms exact/normalized repeats. Other flags establish substantial lexical
reuse, updates or containment, not necessarily an identical article. Different articles about
the same event are not excluded merely for sharing a topic; only the stated reuse thresholds
trigger the conservative policy. Paraphrases and common-event dependence can remain undetected.

Connected reuse groups spanning authors or official partitions are quarantined in full
(24 records). Within one author/partition, keep the first lexicographic otherwise usable copy
(373 redundant records excluded). This leaves 4603 usable source articles for metadata-based
eligibility calculations, not a 50-author experiment. All decisions are persisted in
`tables/record_decisions.csv` and `tables/duplicate_reviews.csv`.

## Selected experiment and limitations

Only one author retains all 100 usable original articles. The predefined complete-first,
coverage-ranked policy therefore selects 13 authors with 1269 articles.
There is one Reuters13 experimental manifest only. No 50-author manifest or model was created.
The selected subset is slightly imbalanced after necessary exclusions; it remains close to the
1300 target without padding or relaxing duplicate thresholds. No classifier performance was used.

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

No retained detected duplicate/reuse pair crosses any selected split. No official test article
is used in training or validation. Residual beat, event, geographical, publisher and editorial
signals can still affect attribution. No claim of topic-independent style learning follows.
No official training or Reuters embedding generation occurred.
