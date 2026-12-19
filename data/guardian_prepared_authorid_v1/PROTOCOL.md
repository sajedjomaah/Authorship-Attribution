# Guardian author-identification correction:guardian-authorid-v1-candidate

Status:data-only candidate prepared for review. No corrected-data inference,feature-impact study,hyperparameter selection or model training has executed. The uncertain CatherineBennett activity box is retained pending a pre-performance decision.

## Immutable reference and scope

Original284articles,13authors,author labels,record IDs,topics,ordering and train/validation/test assignments are preserved. Each protocol remains97/78/109. Originaldata/guardian_prepared,all officialresults,all15neural checkpoints and existing presentations remain untouched. The new candidate isdata/guardian_prepared_authorid_v1;its text pool is ignored underlocal/. Original benchmark outputs remain historical reference rather than being overwritten.

## Exact deterministic correction

Use the reviewed8-record allowlist and three anchored suffix rules recorded insummary.json. Remove only:

1. The terminal line-break marker plus full-author signature inUK/peterpreston/007.txt.
2. The explicit named More-from promotional suffix inWorld/nickcohen/004.txt.
3. The terminal author-branded website token inWorld/georgemonbiot/{001,002,004,005,006,010}.txt.

Each rule must match exactly once and end at the original text end. Preserve every character before that suffix. No global name deletion,no placeholder replacement,no lowercasing,no generic HTML cleanup,no whitespace trimming and no rewriting of article prose. Regular expressions are guarded by exact record IDs and source hashes. The ledger records original/correctedSHA256,raw span,removedSHA256 and lengths without distributing article text.

Onlytext,clean_sha256,normalized_sha256,wordsandcharschange in the8pool rows. Allfields in the276unaffected rows remain identical. raw_sha256andduplicate_groupretain original-source provenance. Corrected manifest copies update only the derived hash/length columns;record IDs,author/topic/split/experiment,rawhashes and groupIDs remain unchanged. Assignment hashes are recorded separately from the changed CSV byte hashes. Do not reuse an original manifest's stale clean hash to load corrected text.

## Integrity already checked

Both datasets attach byrecord_idthrough the established one-to-one loader. All13authors remain in allsplits. No article is empty. Exact and normalized hashes remain unique. The unchanged original5-shingle implementation exhaustively found zero corrected-pool candidates atJaccard>=.8orcontainment>=.9with>=50shared shingles. These checks do not rule out semantic reuse.

The candidatepool SHA256and all current data-artifact hashes are insummary.json. Configuration/reference hashes are inthe correction proposal underverification/guardian_correction. Freeze the final approved data policy/hash before any model scores are inspected. A decision to change the uncertain box requires a new candidate revision/hash and updated ledger first.

## Controlled reevaluation

Reuse the same model revisions,chunking,pooling,feature definitions,Cgrid,tie rules,learning rates,epoch/patience limits and seeds. Fit learned preprocessing on training only. Select C/checkpoints using corrected validation only. Freeze selections before corrected test evaluation. Do not refit on train+validation. New outputs belong underresults/guardian_authorid_v1,not original result directories.

The data pool hash intentionally changes. A dedicated version-aware loading path must verify both original provenance and corrected manifests;never disable original integrity guards or point original models' cache IDs silently at altered text. Reuse raw per-article features/frozen vectors only when text hash,encoder/extractor configuration and dimension match. Retrained partial/full encoders require fresh forward passes for all relevant documents.

The same historical test articles have already been inspected. Corrected comparisons remain corrective/exploratory,not an independent preregistered confirmation. Removing direct author metadata does not prove topic-independent style recognition or resolve dataset-usage uncertainty.
