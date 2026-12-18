# Authorship Attribution: Stylometric Features vs. Embeddings

Completed university NLP research project comparing lexical TF-IDF, 93 interpretable stylometric features, and frozen MiniLM/MPNet embeddings with Logistic Regression.

**Research question:** Does an authorship attribution classifier learn author-specific writing style, or rely on article topics?

## Start here

- [Final research report (Markdown)](reports/final/report.md), [PDF](reports/final/report.pdf), and [editable DOCX](reports/final/report.docx).
- [Scientific discussion and limitations](results/scientific_analysis/scientific_discussion.md).
- [Eight-row representation comparison](results/mpnet_embeddings/phases_3_to_5b_comparison.csv).
- [Publication scope, exclusions, and review checks](docs/PUBLICATION.md).

The report contains 20 main pages and 9 appendix pages, 9 figures, 22 tables, and 14 references. Its title-page submission details still need to be completed. Update the DOCX contents field in Word if using that version.

## Dataset and fixed experiments

The prepared experimental pool contains 284 Guardian articles by 13 authors across Politics, UK and World. Each experiment has 97 training, 78 validation and 109 test articles.

- **A:** mixed-topic, author-stratified allocation, seed 42, matching B's per-author split quotas.
- **B:** Politics training, UK validation, World testing.

Both experiments use the same document pool but different test article identities and overlapping document roles. They are not independent replications. See [the preparation protocol](data/guardian_prepared/PROTOCOL.md) and [persisted manifests](data/guardian_prepared/manifests/).

## Verified final test results

| Representation | A accuracy | A macro-F1 | B accuracy | B macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF | 51.38% | 0.4718 | 52.29% | 0.4805 |
| Stylometry | 74.31% | 0.7292 | 68.81% | 0.6677 |
| MiniLM | 33.94% | 0.3239 | 38.53% | 0.3667 |
| MPNet | 32.11% | 0.3017 | 29.36% | 0.2708 |

Stylometry performed best under these fixed conditions. These results do not establish causal topic dependence, topic-independent style learning, or general superiority over all Transformer approaches. MPNet was an exploratory follow-up after MiniLM results were observed. Phase 6 ablations used validation only; no reduced-feature test improvement is claimed.

## Completed phases

| Phase | Entry point | Saved artifacts |
| --- | --- | --- |
| 1 - Dataset exploration | [01_dataset_exploration.ipynb](notebooks/01_dataset_exploration.ipynb) | [Audit, diagnostics and figures](audits/guardian/) |
| 2 - Data preparation | [02_data_preparation.ipynb](notebooks/02_data_preparation.ipynb) | [Protocol, policy, diagnostics and manifests](data/guardian_prepared/) |
| 3 - TF-IDF baseline | [03_tfidf_baseline.ipynb](notebooks/03_tfidf_baseline.ipynb) | [TF-IDF results](results/tfidf_baseline/) |
| 4 - Stylometric classification | [04_stylometric_features.ipynb](notebooks/04_stylometric_features.ipynb) | [Stylometric results and definitions](results/stylometric/) |
| 5 - Frozen MiniLM | [05_transformer_embeddings.ipynb](notebooks/05_transformer_embeddings.ipynb) | [MiniLM results and configuration](results/transformer_embeddings/) |
| 5B - Frozen MPNet | [05b_mpnet_embeddings.ipynb](notebooks/05b_mpnet_embeddings.ipynb) | [MPNet results and configuration](results/mpnet_embeddings/) |
| 6 - Scientific analysis | [06_scientific_analysis.ipynb](notebooks/06_scientific_analysis.ipynb) | [Validation ablations, per-author errors and figures](results/scientific_analysis/) |
| 7 - Academic report | [report.md](reports/final/report.md) | [PDF, DOCX, figures and verification](reports/final/) |

## Repository structure

```text
Authorship-Attribution/
  audits/guardian/                 # source audit, metadata tables and figures
  data/guardian_prepared/          # manifests, protocol and quality diagnostics
  docs/PUBLICATION.md              # publication audit and local-only exclusions
  notebooks/                      # seven executed research notebooks
  reports/final/                  # report sources, PDF/DOCX, figures and QA
  results/
    tfidf_baseline/
    stylometric/
    transformer_embeddings/
    mpnet_embeddings/
    scientific_analysis/
  scripts/                        # notebook runner and preparation/audit utilities
  src/                            # reusable preparation and feature/inference code
```

## Reviewing and reproducing

The notebooks retain executed outputs, including evaluation tables and figures, so the implementation and findings can be reviewed without retraining. `src/` contains reusable extraction and preparation code; each result directory retains its original configuration, predictions, reports, confusion matrices, validation candidates and run metadata. Small saved classifier-parameter files are included where they already existed.

Exact numerical/software settings are in the original `run_status.json` files. Dependency records are under [audits/guardian/requirements.txt](audits/guardian/requirements.txt), [MiniLM requirements](results/transformer_embeddings/requirements.txt), [MPNet requirements](results/mpnet_embeddings/requirements.txt), and [report requirements](reports/final/requirements.txt). Earlier classical-model phases used scikit-learn 1.6.1. The [report README](reports/final/README.md) explains rendering.

**Raw article text is deliberately absent.** A fresh clone can review all saved work but cannot execute corpus-dependent loading, training or report integrity checks that require the local article pool. Reproduction requires separately obtained, authorized corpus files matching the recorded hashes at the documented local paths. Do not create substitute texts, regenerate splits, or treat the archive's public availability as permission. Report generation verifies the original source pool hash, so it also needs that local artifact.

Original notebooks and the report builder discover the root through `src/guardian_preparation.py`; their existing implementation is preserved. Some saved notes reflect earlier chronological review states; final execution decisions are recorded in the corresponding run metadata. No historical results have been rewritten for publication.

## Dataset usage and exclusions

The Guardian article license and applicable usage basis remain unresolved in the [existing licensing review](results/tfidf_baseline/licensing_review.md). Publishing code and numerical findings does not resolve those rights. This repository omits the original archive, downloaded corpus snapshots, recovered/prepared article bodies, pretrained encoder weights, document-embedding caches, virtual environments and renderer dependencies. The saved metadata/manifests, aggregate figures, numerical feature summaries, prediction labels and existing coefficients remain available for review.

`.gitattributes` disables newline conversion to preserve exact bytes referenced by the existing SHA-256 audit records. The repository stays private; pushing does not grant another ChatGPT session access. To review it through ChatGPT, connect GitHub and authorize this repository in that connection.
