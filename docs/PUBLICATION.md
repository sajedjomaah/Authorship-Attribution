> Historical phase record. For the current standalone workflow and optimized publication scope, use [REPRODUCTION.md](REPRODUCTION.md). Historical outputs mentioned here may be local-only; see [exclusion manifest](final_packaging/excluded_files.csv).

# GitHub publication scope

Publication preparation: 18 December 2026. Existing repository: `sajedjomaah/Authorship-Attribution`, existing default branch `main`, existing private visibility retained. No repository is created and no force push is used.

## Included work

All existing source modules, utility scripts, seven executed notebooks, audit tables and figures, preparation protocol/policy/diagnostics, exact A/B manifests, experimental CSV/JSON results, validation searches, predictions, classification reports, confusion matrices, feature definitions, coefficients, ablation/error analyses, classifier parameter archives and final Markdown/PDF/DOCX report with figures and verification records are included.

Only publication documentation and ignore/attribute rules are added or updated. Scientific source, notebooks, datasets, manifests, metrics and reports are preserved byte-for-byte. A SHA-256 preservation snapshot and publication checks are retained locally in `.git/` rather than adding temporary scan files to the project.

## Intentionally excluded local artifacts

| Path or category | Reason |
| --- | --- |
| `audits/guardian/source/` | Original Guardian ZIP and downloaded corpus/card/loader snapshots; original corpus redistribution rights are unresolved. Source-code URLs, revisions and hashes remain documented. |
| `data/guardian_prepared/local/` | Recovered records and primary article bodies; copyrighted corpus text is local-only. |
| `models/` | Re-downloadable third-party pretrained weights and model download caches; exact revisions/configuration/hashes remain in results. |
| `results/transformer_embeddings/cache/` and `results/mpnet_embeddings/cache/` | Regenerable document embeddings and per-record inference caches. |
| `.venv_transformer/`, other virtual environments, and `.deps/` | Machine-specific installed packages; original requirements/version records are included. |
| `__pycache__/`, notebook checkpoints and tool caches | Regenerable runtime files. |
| `reports/final/qa/previews/` | Redundant full-page raster previews; final figures, contact sheets and layout/metric audits are included. |
| Credential/environment files and local IDE/OS metadata | Not part of scientific implementation or results. No detected secret is deliberately published. |

The small `results/*/classifier_parameters_*.npz` files are existing classifier coefficients/scalers, not encoder checkpoints or document-embedding caches, and are included.

## Checks before pushing

- Verify the existing Git remote/branch and current remote head; preserve the current private audience.
- Enumerate publication candidates, inspect notebook outputs and data-column names, and check file sizes.
- Scan for credential-like tokens, private-key markers, credential URLs and sensitive filenames without printing possible secret values. Review machine-generated artifacts as well as text sources.
- Check candidate content for substantial source-article excerpts and inspect whether any CSV exposes article-body/snippet fields. Exclude raw text and corpus archives regardless of whether scanning finds excerpts.
- Verify staged Git blobs against original file bytes; newline normalization is disabled because recorded SHA-256 values include original line endings.
- Verify the preservation hashes of all pre-existing scientific artifacts before committing/pushing.
- After pushing, compare the local commit with the remote branch and GitHub's commit/tree metadata, and check the working tree.

Automated scanning reduces accidental disclosure risk; it does not certify a legal permission or prove that every possible secret pattern is absent. The existing dataset-usage uncertainty remains documented, without a new legal conclusion. No implementation changes, model training, inference, split changes, or metric changes are performed for publication.

## Review access

The GitHub repository is private. A successful Git push makes the files available to authorized GitHub users, not automatically to an arbitrary ChatGPT conversation. Connect the GitHub integration to the correct account and authorize `sajedjomaah/Authorship-Attribution` for repository review; do not share a personal access token in chat or change visibility merely to bypass access setup.
