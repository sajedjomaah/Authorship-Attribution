> Historical phase record. For the current standalone workflow and optimized publication scope, use [REPRODUCTION.md](REPRODUCTION.md). Historical outputs mentioned here may be local-only; see [exclusion manifest](final_packaging/excluded_files.csv).

# Reviewing, verifying and reproducing the project

Run commands from the repository root using Python 3.11 (historical runs used 3.11.4).
No scientific settings, texts, manifests, predictions or result files were changed by the refactor.
The historical source checkpoint is `ff948842840d9911ee1a972137e8fabce6df44f9`.

## 1. Review existing results without fitting anything

Read `results/mpnet_embeddings/phases_3_to_5b_comparison.csv`, the individual
`test_comparison.csv` files, classification reports and confusion matrices.
The historical Guardian-only report remains preserved locally; current interpretation is in `results/guardian_authorid_v1/science/scientific_synthesis.md`.
All notebook outputs are retained from their original runs. Refactored cells have
not been executed end to end; historical outputs are not evidence of executing the new source.
Original run metadata and notebook-source hashes intentionally still describe the original code.
Use Git at the checkpoint above to inspect that exact historical source.

## 2. Run verification without changing official artifacts

For classical checks, install the existing dependencies only if needed:

```powershell
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests -v
```

For the complete synthetic encoder checks, use the recorded Transformer environment:

```powershell
python -m pip install -r results/transformer_embeddings/requirements.txt
python -B -m unittest discover -s tests -v
# On this project's existing Windows environment:
.\.venv_transformer\Scripts\python.exe -B -m unittest discover -s tests -v
```

Tests perform small synthetic Logistic Regression fits against reference outputs from
the original implementation. They never fit official corpus classifiers, download models,
run a pretrained encoder, or write under `results/`, `data/`, `audits/` or `reports/`.
Synthetic cache and CSV-export tests use temporary directories.

`tests/reference_artifacts.json` records original scientific artifact hashes, original
notebook-output hashes, scientific-setting expressions and synthetic reference outputs.
Missing intentionally local data/weights/caches are reported; checks requiring an absent
article pool or embedding cache are skipped. Skips are not verification of that behavior.
If PyTorch is missing, the synthetic encoder tests are skipped. Saved numerical checks
and stylometric prediction reconstruction still run without PyTorch.

The full local suite checks all 93 feature values/order, all eight test metrics/reports/
confusions, training scaler statistics, saved stylometric/embedding predictions, ablation
validation selection, chunk boundaries, masked pooling, normalization and cache behavior.
It does not claim independent reproduction of pretrained encoder inference or historical
TF-IDF test predictions from fitted parameters (that vectorizer/classifier was not saved).

## 3. Execute the notebooks as a new reproduction

Notebook execution writes results, figures and run metadata. Use a disposable project copy
with the required local artifacts; retain this repository's historical results unchanged.
Do not run all notebooks merely to inspect saved results or test this refactor.

Open the relevant notebook and use Run All, or use the original runner, for example:

```powershell
python -B scripts/execute_dataset_notebook.py notebooks/03_tfidf_baseline.ipynb
```

The runner saves executed outputs to the specified notebook. Source notebooks are ordered
01 exploration, 02 preparation, 03 TF-IDF, 04 stylometry, 05 MiniLM, 05B MPNet and 06 analysis.
With matching prepared data already present, reproduction of models starts at 03; there is
no reason to repeat 01 or 02. Model selection remains validation-only with seed 42 and
C candidates `[0.1, 1, 10]`. Classical phases/ablations break macro-F1 ties by accuracy then
smaller C; encoders break macro-F1 ties by smaller C only. No train+validation refit is added.

Prerequisites include the authorized local article pool at
`data/guardian_prepared/local/primary_document_pool.jsonl`, the existing manifests and
unchanged upstream artifacts required by hash checks. These local-only inputs are absent
from GitHub and the review ZIP. Do not invent substitute data or regenerate splits.
Upstream reproduction changes timestamps/hashes: reproduce dependent phases in order in
the disposable copy, rather than weakening integrity checks or editing historical metadata.
The existing dataset-usage caveat remains documented in the licensing review.

## 4. Regenerate embeddings only when intentionally reproducing

The MiniLM and MPNet notebooks load their exact pinned revisions and tokenizer-specific
limits. Local model files live under `models/<representation>/<revision>/`.
Missing files require network access to the pinned public model; the notebooks never execute
remote Python code. No such model download or inference occurred during refactoring.

With `results/<representation>/cache/` present, matching article/configuration keys reuse
existing vectors. Missing/mismatched keys require encoder inference. Do not delete or edit
historical caches to force a run in this repository. Copy artifacts to a disposable working
copy for deliberate regeneration. The inference implementation and MPNet adapter remain
byte-for-byte unchanged, preserving the existing cache configuration hashes.

## 5. Development-only and frozen tools

`scripts/build_preparation_notebook.py` generates notebook structure and clears outputs.
It now requires explicit `--overwrite`; normal execution uses the notebook or runner instead.
The historical report builder and artifacts are preserved locally and omitted from the optimized publication view.
The report builder is not part of regression testing and was not expanded or executed.

## Shared code map

- `src/experiment_data.py`: file loading, one-to-one text joins, hashes, split summaries.
- `src/classification.py`: metrics, phase-specific ranking, scaled LR selection, CSV exports.
- `src/encoder_workflow.py`: pinned model loading and ordered document iteration.
- Existing feature/extraction modules: unchanged scientific calculations and cache behavior.
- Notebooks: visible experiment settings, TF-IDF fitting, model-specific limits, plots,
  interpretability and scientific discussion.

No topic probe, uncertainty experiment, cleaned-text experiment, additional model,
presentation or interactive application is introduced by this refactor.
