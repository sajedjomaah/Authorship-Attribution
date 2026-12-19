# Standalone reproduction and demonstration

This is a publication view. Article bodies, Transformer weights, embedding caches,
private speeches and backup decks are deliberately absent. Historical provenance
records retain their original paths and hashes; they are records, not setup commands.
No private Git commits, `.git` directory or original workstation layout is required
by the supported workflow below. Use Python 3.11 and the pinned requirements.

## Quick review (no corpus, encoder or training)

From the repository folder in PowerShell:

```powershell
py -3.11 -m venv .venv_reuters
.\.venv_reuters\Scripts\python.exe -m pip install -r requirements/reuters_cpu.txt
.\.venv_reuters\Scripts\python.exe -m pip install -r requirements/scientific_analysis.txt
.\.venv_reuters\Scripts\python.exe -m pip install --no-deps --target demo/local/ui_deps -r requirements/demo_ui.txt
.\.venv_reuters\Scripts\python.exe -B scripts/reproduce_corrected.py --stage verify
.\.venv_reuters\Scripts\python.exe -B scripts/check_tests.py --output verification/local/public_tests.json
.\.venv_reuters\Scripts\python.exe -B demo/start_dashboard.py
```

Or double-click `demo/Launch_Demo.cmd`. `demo/Fallback_Demo.cmd` prints verified
saved predictions without a browser. The launchers use `.venv_reuters`, or the
absolute interpreter specified by `NLP_DEMO_PYTHON`. Saved mode is the default
when the selected corpus is absent. It reads official predictions, never claims
live inference and never invents candidate scores. Custom text is live-only.
TF-IDF and stylometry custom-input inference use the included fitted objects;
select **Live CPU inference**, then **Paste an article** or **Synthetic example**.
Top-three values are uncalibrated decision scores. No training occurs in the demo.
The dashboard binds only to 127.0.0.1. Keep the demonstration separate from the
five-minute presentation. Missing held-out text requires saved mode or acquisition
of authorized prepared text; it is never substituted with generated prose.

## Authorized inputs and model acquisition

The existing Guardian usage uncertainty remains documented in
`results/tfidf_baseline/licensing_review.md`. The commands do not grant dataset
rights. Obtain authorized copies before performing corpus-based reproduction.

- Guardian source: `Efstathios/guardian_authorship`, dataset revision
  `c597cae2314ea05de6792a5a7d5f1185f639d2a0`. Follow
  `audits/guardian/AUDIT_REPORT.md`, `data/guardian_prepared/PROTOCOL.md` and
  `notebooks/02_data_preparation.ipynb` in a separate input-preparation folder.
  Preserve decoding/recovery decisions and frozen manifests. Preparation entry
  points are in `src/guardian_preparation.py` and notebook 02. Do not substitute
  a different download revision or improvise missing article recovery.
- Original prepared Guardian pool must be at
  `data/guardian_prepared/local/primary_document_pool.jsonl`, SHA-256
  `5b482ae667ccb6342a11311cd53419633ced86c33c3e5b3987e9a49d55ac7b3d`.
  The corrected replay applies the eight allowlisted terminal-suffix removals
  from `data/guardian_prepared_authorid_v1/PROTOCOL.md`, retaining the uncertain
  Catherine Bennett box. Its pool must hash to
  `0f8e94436526727777dd6b165db8b111f15eb51f9a9aed012b95e1cc7ecb6c41`.
  IDs, labels and train/validation/test assignments are unchanged.
- Reuters: follow `docs/REUTERS_PHASE_2B.md`, its UCI provenance and preparation
  policy. `python -B scripts/prepare_reuters.py --download` runs only in the
  separate authorized input folder. The existing subset/manifests must match;
  no Reuters training is needed for the corrected Guardian replay.
- MiniLM encoder: download the exact revision below, not repository `main`:

```python
from huggingface_hub import snapshot_download
snapshot_download(repo_id="sentence-transformers/all-MiniLM-L6-v2",
    revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    local_dir="models/transformer_embeddings/1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
```

The replay checks every recorded model artifact SHA in
`results/transformer_embeddings/run_status.json`. Full text is chunked into
254 content tokens plus two special tokens, using the existing frozen extractor.
Original aggregate embeddings can be supplied as runtime assets; otherwise the
replay recreates them with inference and checks their exact matrix hash.
Do not silently accept hash differences caused by a different software stack.

Scientific masking also needs NLTK 3.9.1 `averaged_perceptron_tagger_eng` and
`punkt_tab`. Download with `python -m nltk.downloader -d
results/scientific_analysis_phase3/local/nltk_data averaged_perceptron_tagger_eng
punkt_tab` (one command). Supply these resources in the authorized asset folder.
Reuters pools are required for shared descriptive feature plots and text-only
masking preparation; canonical Reuters model results are reused without fitting.

## Isolated corrected replay (future, expensive, opt-in)

Choose a fresh sibling workspace outside the publication folder. The asset folder
contains only the runtime paths listed above. It is not a private research checkout
requirement: source, configurations, results and provenance come from this public
folder. `--assets` is optional for setup; missing inputs produce explicit errors.

```powershell
python -B scripts/reproduce_corrected.py --stage setup --workspace ../guardian_replay --assets ../authorized_inputs
python -B scripts/reproduce_corrected.py --stage inputs --workspace ../guardian_replay
# The remaining commands FIT models and were NOT run during final packaging.
python -B scripts/reproduce_corrected.py --stage classical --workspace ../guardian_replay --execute-training
python -B scripts/reproduce_corrected.py --stage neural --workspace ../guardian_replay --execute-training
python -B scripts/reproduce_corrected.py --stage science --workspace ../guardian_replay --execute-training
python -B scripts/reproduce_corrected.py --stage finalize --workspace ../guardian_replay --execute-training
```

`inputs` performs deterministic data correction and frozen inference only.
`classical` selects C independently for the three representations and two Guardian
protocols, locks validation selections, then evaluates test sets. `neural` runs
all six original configurations sequentially with seed 42, locks all selected
checkpoints before testing. `science` refreshes the approved masking, formatting,
ablation and topic diagnostics; it does not add research. `finalize` refreshes
errors and paired uncertainty, verifies predictions/metrics/confusions and writes
`../guardian_replay/release`. Historical comparison/sensitivity score records are
retained in the public source; replay does not reconstruct the excluded original
sensitivity models or retrain Reuters. The historical MPNet follow-up remains
exploratory, outside the six main configurations.

Scratch routing aliases corrected data to the original loader path and redirects
scientific outputs in the copied `phase3_methods.py`. `routing.json` records exact
before/after source hashes; no learning algorithm or hyperparameter is changed.
The original folder and saved scientific results are never overwritten. All six
neural checkpoints and per-run metadata are written only in the fresh workspace.
A full replay may take hours on CPU; historical per-run timings are in run summaries.
Exact performance reproduction remains conditional on authorized source bytes,
pinned software/hardware numerics and encoder hashes. Training was deliberately
not executed as part of this packaging task; setup, routing, read-only verification,
unit tests and demonstration were tested separately.

## Live Transformer and held-out demonstration assets

For custom frozen MiniLM LR inference, install the pinned encoder above. For neural
inference also restore the matching approved checkpoint at the path indicated in
`demo/run_demo.py`, or regenerate it with the explicit isolated training workflow.
There are no public fine-tuned weight downloads. Checkpoints are local-only.
For Guardian held-out examples restore the corrected pool at
`data/guardian_prepared_authorid_v1/local/primary_document_pool.jsonl`; Reuters uses
`data/reuters_prepared/local/primary_document_pool.jsonl`. Verify prepared summaries
and all hashes. Never publish these local directories. The quick demo remains
usable without these optional assets.

## Packaging and collaboration

`docs/final_packaging/excluded_files.csv` lists every approved removal and its
original hash. Canonical Reuters learning curves and masking evidence remain under
`results/scientific_analysis_phase3/3B` and `3A/reuters`. The historical report and
recovered sensitivity models remain in the original research workspace and commit
65e2f731, not the optimized candidate. Detailed memory CSVs are excluded; runtime
JSONs, child-memory summaries, run summaries and parameter checks remain.

Do not edit/regenerate `deliverables/corrected/main_presentation.pptx` or `.pdf`
in this branch. Slide 1/page 1 still contains `[Student name]`, `[Student ID]`,
`[University / course]` and `[Date]`. Ten slides and the private 424-word speech
are preserved; speech and backup decks stay outside publication. Final PDF export
and speech alignment will be checked after the teammate completes the design.
Before a future merge, fetch origin and merge latest origin/main into this branch;
retain the teammate's latest presentation assets when resolving binary conflicts.
Review the resulting diff before merging packaging into main. Do not copy a stale
presentation from the research workspace. No merge or push is part of this handoff.
An extracted submission must omit `.git` (including a worktree pointer).

Historical one-off preservation/audit utilities such as `file_audit.py`, `final_integrity.py`, `verify_candidate.py`, `finish_reuters_neural.py` and `finish_scientific_analysis_phase3.py` retain their chronological context and are not standalone replay entry points. They are not invoked by the supported corrected workflow. Their old private snapshots are not necessary to run the public quick checks or corrected replay. Original numerical/provenance records are intentionally unchanged.

To repeat the demonstration verification: `python -B scripts/check_demo.py --output verification/local/demo_checks.json`. It checks saved predictions and real custom TF-IDF/stylometry scores, then starts and stops only its own test servers.

The future replay release contains freshly computed numerical analyses; the approved scientific discussion and presentation remain the separately preserved published documents. Do not automatically regenerate narrative or presentation assets from a training replay. Reconcile any unexpected numerical discrepancy before reusing published interpretations.
