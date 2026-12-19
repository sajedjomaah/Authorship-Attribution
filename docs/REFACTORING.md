# Behavior-preserving code simplification

## Checkpoint and scope

Original commit: `ff948842840d9911ee1a972137e8fabce6df44f9`.
Local branch: `refactor/behavior-preserving-simplification`.
No commit, push, official model retraining, encoder inference, new scientific experiment,
report regeneration or dataset modification was performed for this phase.

A pre-edit snapshot in `.git/refactor_reference.json` records 817 original file hashes.
`tests/reference_artifacts.json` retains the 810 immutable artifact hashes, five original
notebook-output hashes, protected scientific expressions and original-code synthetic outputs.
The seven mutable originals are README, the development generator and five model/analysis
notebooks. Phases 1 and 2, the feature extractor, Transformer extractor, MPNet adapter,
all historical results, manifests, configurations and reports remain byte-identical.

## Changes

- Shared loading, joins and integrity checks: `src/experiment_data.py`.
- Shared metrics, scaled LR selection and CSV exports: `src/classification.py`.
- Shared encoder loading and ordered document iteration: `src/encoder_workflow.py`.
- The notebooks retain visible settings, training-only TF-IDF fitting, tokenizer-specific
  token limits, plots, interpretability and scientific discussion.
- Classical and encoder tie-break rules remain distinct and explicitly tested.
- TF-IDF numerical discussion now derives its values from computed tables.
- Unused notebook imports were removed only after checking references across all cells.
- The notebook generator requires `--overwrite`; it is explicitly development-only.
- The report-building infrastructure was left unchanged and frozen.
- README, root dependency entry point and reproduction instructions now describe verification,
  historical-output provenance and deliberate notebook/embedding reproduction separately.

## Code size

Counts below include blank/comment lines in Python code cells, not Markdown or saved output.

| File | Before | After |
| --- | ---: | ---: |
| Notebook 03 | 279 | 249 |
| Notebook 04 | 316 | 245 |
| Notebook 05 | 396 | 308 |
| Notebook 05B | 443 | 355 |
| Notebook 06 | 345 | 339 |
| Notebook code total | 1779 | 1496 |
| New shared modules | 0 | 182 |
| Development generator | 158 | 165 |

Notebook code falls by 283 lines (15.9%). Including the new shared modules, the model/analysis
implementation falls from 1779 to 1678 lines (5.7%). This is consolidation, not removal of
scientific checks. The two test modules add 484 lines of independent verification; test and
documentation lines are deliberately reported separately from implementation reduction.
The shared modules contain only focused functions, with the longest function at 20 lines.

## Verification

Full local command:

```powershell
.\.venv_transformer\Scripts\python.exe -B -m unittest discover -s tests -v
```

Result: 19 tests passed, 0 failures, 0 skips in the complete local environment.
Checks cover original-code synthetic references for classical/encoder selection, TF-IDF
and ablation wrappers; phase-specific ties; loading/order/hash failure paths; all 26412
stylometric values and 93 feature descriptions; training scaler statistics; saved stylometric,
MiniLM and MPNet validation/test prediction reconstruction; all eight test metrics/reports/
confusion matrices; equivalent CSV exports into temporary directories; ablation validation
IDs and selections; original notebook outputs; scientific settings; synthetic token coverage,
attention-mask pooling, special tokens, weighted aggregation, L2 normalization, frozen loading,
MPNet compatibility, cache hits/invalidation/corruption and development-generator protection.
All 810 immutable reference artifacts were present and matched their recorded hashes.

## Verification boundaries

The refactored notebooks were not executed end to end because doing so would refit official
models, run encoder inference checks and overwrite historical artifacts. Saved notebook
outputs remain labelled as historical. Original run-status source hashes intentionally refer
to the original checkpoint rather than being rewritten to imply a new run.
No new independent verification of pretrained model inference is claimed. The full historical
TF-IDF vectorizer/classifier was not saved, so historical TF-IDF parameter replay is unavailable;
its saved metrics and exported predictions are verified, and its refactored selection function
matches the original on synthetic data. Ablation candidate fits were not repeated on the corpus.

No scientific correctness defect requiring changed behavior was found during this refactor.
Existing dataset-usage uncertainty and scientific limitations remain unchanged.
