> Historical packaging handoff at d9aa2e9. The subsequently approved eleven-slide presentation integration is documented in [final publication verification](../final_publication/verification.json).

# Final packaging and reproducibility handoff

Work is confined to the local `final-packaging` branch, based on published commit
`65e2f731cccc8579b3b9ccf52d1b9a824e04a484`. No merge, push, ZIP, submission,
new official training or new research experiment was performed. The local commit
identifier is supplied in the completion response and by `git log -1 --oneline`.

## Publication-only cleanup

| Approved removal | Files | Bytes | Reason |
| --- | ---: | ---: | --- |
| Historical Guardian-only report subtree | 27 | 4,103,363 | Superseded standalone report and duplicate document formats |
| Copied Reuters learning curves | 222 | 4,832,558 | Byte-identical canonical evidence retained under scientific_analysis_phase3/3B |
| Copied Reuters masking subtree | 32 | 764,026 | Byte-identical canonical evidence retained under scientific_analysis_phase3/3A/reuters |
| Recovered original sensitivity fitted objects | 8 | 1,583,607 | Historical diagnostic scores retained; objects not used by current demo |
| Detailed memory traces | 42 | 902,407 | Runtime summaries, child/preflight memory and parameter evidence retained |
| **Total removed** | **331** | **12,185,961** | Research originals preserved |

See [every removed path and original hash](excluded_files.csv). The untouched
published worktree still contains all 2,069 original publication files with matching
hashes. The research workspace retains originals and all 21 checkpoints. New
reproduction code, tests and handoff evidence account for the small increase over
the original optimized-size estimate. Actual final counts are in
[packaging_size.json](packaging_size.json), excluding Git metadata, ignored inputs,
verification scratch folders, environments and caches.

## Structure and references

- `src/`: existing scientific feature extraction, classification and training code;
  no scientific source module was changed.
- `configs/`, `data/*/manifests/`, `audits/`: frozen methodology, assignments,
  provenance and numerical audit summaries; no article bodies.
- `notebooks/`: chronological review notebooks with cleared publication outputs.
- `results/`: unchanged original/corrected Guardian and Reuters scientific evidence,
  six main configurations and historical exploratory MPNet.
- `deliverables/corrected/`: untouched ten-slide PowerPoint/PDF and updated demo
  instructions; backup decks and speeches remain private.
- `demo/`: fitted-model local CPU dashboard and Windows launchers.
- `scripts/`: portable replay, exact-count test runner and demo verification.
- `requirements/`, `tests/`, `verification/`, `docs/`: environment, invariants,
  chronological provenance and handoff.

[Complete file tree](FILE_TREE.txt). Canonical Reuters evidence paths and presentation
numerical source references were updated; exact source hashes still match. Historical
provenance manifests intentionally record their former paths and are not active
instructions to regenerate old work. Approved documentation transformations have
explicit hashes in PUBLICATION_VIEW.json; original regression expectations remain.

## Verification

| Suite | Methods | Successful | Skipped methods | Skip records | Failures / errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local assets available | 65 | 65 | 0 | 0 | 0 / 0 |
| Standalone publication folder | 65 | 58 | 7 | 8 | 0 / 0 |

[Local exact counts](local_tests.json), [public counts and skip reasons](public_tests.json).
The public skips are: held-out corpus/live agreement (one method), the two aggregate
embedding caches (one method, two subtest skips), full protocol data checks (one),
NLTK POS-mask invariants (two), prepared-pool feature reconstruction (one), and
Reuters cache/identity validation (one). These require intentionally excluded article
pools, embedding caches, pinned encoder artifacts or NLTK resources. The six
asset-free scientific methods now run; the former class-wide skip is removed.
Four new tests cover standalone setup, opt-in/boundary guards, canonical evidence
hashes and approved exclusions. Existing tests were retained. Synthetic unit-test
fits are distinct from official dataset training.

[Preservation evidence](preservation.json): all 21 checkpoint hashes match; retained
scientific files, configurations, pools/manifests and official results are unchanged.
PowerPoint/PDF bytes match the published candidate. [Numerical quick check](numerical_verification.json)
recalculates all six configurations for three protocols; corrected Guardian metrics
and confusion matrices agree with prediction exports. Reuters model outputs are
unchanged and existing regression tests verify their saved numerical artifacts.

## Standalone reproduction

Use [the quick-start and explicit replay procedure](../REPRODUCTION.md).
Setup succeeds from a filesystem-only copy with no `.git` directory. A separate
asset-enabled run reproduced the original and corrected input hashes, all IDs/splits,
eight suffix removals/276 unchanged articles, pinned encoder checks, original cache
verification and corrected frozen embeddings. [Setup evidence](replay_setup_verification.json).

Official training is opt-in and writes only to a fresh external replay workspace.
The existing algorithms, grids, tie rules, seeds, chunking and validation-before-test
locks are reused. Private historical Git snapshots are not required. Canonical Reuters
results are reused; no Reuters experiments are repeated. The expensive fitting,
neural training and full scientific replay stages were implemented but deliberately
not run under the current no-retraining constraint. Missing-cache full re-encoding
is implemented with an exact original matrix-hash check; the verification used the
existing verified original aggregate cache. This is not a claim of a newly executed
end-to-end training reproduction. Dataset access remains conditional on separately
obtained authorized source bytes; the existing usage caveat is unchanged.

## Demonstration and presentation

[Demo checks](demo_checks.json) passed in the standalone copy: all 18 saved model/protocol
combinations, six live TF-IDF/stylometry custom-input cases with actual top-three
scores and measurements, comparison widgets, Windows launch/fallback and manual
loopback HTTP health. Tests prohibit fitting. Saved predictions are explicitly
labelled, lack invented scores and never impersonate live inference. Optional
held-out texts, encoders and neural checkpoints are documented separately.

No presentation file was edited, regenerated, exported or replaced. Ten slides
remain. The original private 424-word speech remains outside publication; the demo
is separate from the five-minute presentation. Slide 1/page 1 placeholders are
`[Student name]`, `[Student ID]`, `[University / course]`, `[Date]`.
Teammate design changes, matching PDF export, speech alignment and final timed
rehearsal remain student actions after the teammate finishes.

## Safe future integration and remaining actions

1. Finish the teammate's design and identity details on main; verify the matching PDF
   and speech alignment afterwards. Preserve the five-minute limit.
2. Before any future merge, fetch origin and integrate latest origin/main into
   final-packaging. The branch has no presentation edits, so the teammate's changes
   should merge cleanly. If binary conflicts occur, retain the latest teammate's
   main PowerPoint/PDF; do not restore a stale research copy.
3. Review the packaging diff and both suites before an authorized merge/publication.
   No merge or push was performed here.
4. For an eventual extracted submission, omit `.git`, including this worktree's
   physical pointer, and all ignored runtime/private assets. No archive was made.
5. Keep article-usage uncertainty and exploratory follow-up limitations disclosed.
   Full future training reproduction requires authorized datasets and pinned inputs.

No new scientific result or conclusion is introduced by packaging. The corrected
Guardian result tables and unchanged Reuters comparison remain authoritative.
Elapsed implementation/check time is recorded in packaging_size.json from the
logged packaging baseline; commit verification adds a small final interval.
