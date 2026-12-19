# Current benchmark and final verification

Guardian current results are in `results/guardian_authorid_v1/`; Reuters results are unchanged. Original data, manifests, outputs, reports, presentations and 15 neural checkpoints remain historical references. The six matched corrected Guardian checkpoints are separate. Historical MPNet is explicitly original-data exploratory evidence outside the main six-model comparison.

## Data and matched correction

The approved exact-ID, suffix-only correction removes eight confirmed non-editorial identity cues. The pool remains 284 articles and 13 authors with unchanged 97/78/109 assignments. Catherine Bennett's uncertain activity box is retained with disclosure. Do not scrub ordinary names in prose. See `data/guardian_prepared_authorid_v1/PROTOCOL.md` and `verification/guardian_correction/AUDIT_FINDINGS.md`.

All main Guardian selected C values, neural epochs and 109 test predictions per model/protocol are unchanged after full matched reevaluation. Some raw features, vectors, coefficients, ablation validation scores and topic-probe measurements changed. These findings do not establish that identity metadata can never matter or that the corpus is free of every identity cue. Prior test inspection makes the follow-up exploratory.

## What was independently checked

- Clean Python 3.11.4 environment without system-site packages, CPU PyTorch 2.6.0, pinned Transformers/scikit-learn/Streamlit; installation and package checks recorded in `verification/phase5/`.
- Seven historical Guardian notebooks 01-06 including 05b executed in an independent copy; pool/manifests, all 93 features, selected C values, predictions, reports and confusions matched protected originals.
- Original Guardian masking, topic, formatting, article-error and bootstrap tables independently replayed and matched. Reuters scientific tables and learning curves were reused unchanged.
- Fresh complete-article inference checked three original MiniLM articles and one historical MPNet article against their caches; this is not a fresh full-corpus MPNet re-encoding. Eight corrected MiniLM embeddings were freshly computed; unchanged verified embeddings reused.
- All 15 historical checkpoints loaded on CPU with verified hashes, classes and parameter counts. One held-out prediction per checkpoint matched; all saved test metrics/confusions were recalculated. This is not a repeat of full Reuters neural test inference or training.
- All 636 Reuters held-out predictions for each existing classical fitted model were reproduced without refitting. Reuters preparation/learning-curve/training experiments were not repeated under the current no-repeat instruction.
- Corrected Guardian classical selection, six neural training runs, validation locks, complete test evaluations and dependent Guardian analyses completed. Exported metrics agree with predictions and confusion matrices.
- Result-view notebooks 08 and 10-14 executed without official training. Notebooks 07/09 were reviewed and verified through saved inputs/fitted artifacts, not regenerated/refitted. Notebook 15 is the current fitting-free review.

Headless historical notebook replay sets `MPLBACKEND=Agg`; the recorded reproduction runner does this automatically. This avoids GUI initialization in the lightweight IPython runner.

The historical `docs/REPRODUCIBILITY.md` records the earlier refactor stage; its then-pending status is superseded by this document and the current verification evidence. Do not interpret old plan-status files as the status of the completed correction.

## Reproduction and assets

Use Python 3.11 and install `verification/phase5/environment_requirements.txt` in a fresh environment. Exact installed versions are recorded in `verification/phase5/installed_versions.txt`. The existing environments were not replaced. NLTK resource hashes and the encoder revision remain in the frozen scientific protocol and per-run configurations.

Review current results without fitting:

```powershell
python -B scripts/execute_dataset_notebook.py notebooks/15_corrected_guardian_benchmark.ipynb
python -B -m unittest discover -s tests -v
```

Full matched reproduction requires separately available authorized original/corrected local pools, the original frozen manifests, pinned pretrained files, historical checkpoints for fixed-model sensitivity, and verified frozen caches. Never substitute articles or regenerate splits. Corrected checkpoint configuration paths describe the isolated execution layout; `benchmark.json` supplies the mapping to the exported namespaced layout. Keep the original model/configuration metadata unchanged.

The exact executed runners are under `verification/guardian_correction/scripts/`: `execute_correction.py` (embedding updates, sensitivity and classical selection), the existing `scripts/run_guardian_neural.py --execute` inside an independent corrected workspace (six Guardian runs), `refresh_science.py` (Guardian-only dependencies), and `finalize_results.py`. Setup and asset requirements must be satisfied before reproduction; the runners refuse to overwrite completed runs. Do not run these training actions merely to review outputs.

## Demonstration

Double-click `demo/Launch_Demo.cmd`. Current Guardian predictions use corrected fitted objects and checkpoints. Reuters uses the original fitted objects. The dashboard never trains. Custom inputs have unknown true authors and remain closed-set predictions among 13 candidates. Candidate scores are uncalibrated decision values/logits.

The lightweight publication copy supports saved-output fallback without article bodies, embeddings or checkpoints. Missing local live assets produce a clear error. Small LR objects support appropriate custom-input paths; Transformer inference additionally requires the pinned encoder, and neural inference requires separately retained checkpoints. `demo/Fallback_Demo.cmd` is the secondary terminal fallback. Optional `NLP_DEMO_PYTHON` selects an already installed Python environment; ordinary local launch needs no environment variable.

## Limits and publication

Small data, author imbalance, 97 Guardian training documents, different A/B test articles, topic/style confounding, few neural seeds, imperfect masking, chunk pooling and repeated test inspection limit inference. Dataset-usage uncertainty remains documented; excluding bodies does not settle all rights questions. No new permission is claimed.

Definitive presentation: `deliverables/corrected/main_presentation.pptx` and its native PowerPoint PDF export contain 11 slides/pages. The teammate design and supplied author names are preserved; the approved slide 8 caveat was applied. Speaker notes and both prior/new speech copies remain local. Speech duration is deferred by the user and is not certified within five minutes. The demonstration remains separate.

The separately reviewed public branch based on `origin/main` combines the approved final-packaging changes and final presentation. It is the only branch authorized for publication. The research verification branch and its private history must not be pushed. No ZIP or university submission is part of publication.

## Final packaging handoff

The targeted packaging checks are recorded in [final_packaging/HANDOFF.md](final_packaging/HANDOFF.md). All 21 checkpoint hashes and unchanged presentation bytes were verified. The asset-enabled suite passes all 65 methods; the standalone suite has 58 successful methods, seven skipped methods/eight skip events, zero failures/errors. No official fitting occurred. [Portable reproduction](REPRODUCTION.md) supersedes private historical workspace setup instructions.
