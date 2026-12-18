# Final research report

- `report.md`: complete editable report. Edit prose here; numeric tables between the named HTML comments are regenerated from the saved project artifacts.
- `report.pdf`: the checked, paginated reference version, with a generated table of contents, numbered figures/tables, links and page numbers.
- `report.docx`: editable Word version with a table-of-contents field. In Word, select all and press F9 to update the contents and pagination. Its pagination can differ from the PDF; no Word/LibreOffice renderer was available for a separate DOCX visual inspection.
- `figures/`: nine report figures generated from original manifests, predictions, confusion counts and Phase 6 summaries. All use only existing results.
- `tables/`: verified full-precision main results and the complete 93-feature definition/group mapping.
- `verification.json`: protected-artifact hashes, report hashes, source lineage, checks and page counts.
- `qa/`: metric differences, page-layout audit, heading pages, figure inventory and PDF contact sheets. Full per-page previews are ignored under `qa/previews/`.

## Regenerate

From the project root, install the report-only dependencies if needed:

```powershell
python -m pip install --target reports/final/.deps -r reports/final/requirements.txt
python reports/final/build_report.py
```

The builder automatically adds its local `.deps` directory to Python's import path. It also uses the already installed NumPy, pandas, Matplotlib, scikit-learn and Pillow dependencies of this project. Windows Georgia/Arial/Consolas font files are used for the PDF; adjust the font map in `build_report.py` on another operating system.

The build verifies existing scores against predictions, reports, confusion matrices and manifest IDs; verifies the ablation validation predictions; refreshes tables and figures; renders PDF and DOCX; and checks PDF text, figures, citations, page bounds and unchanged scientific artifacts. It does **not** train any classifier, run encoder inference, download a model, regenerate the dataset, change prior notebooks or write to Git.

Inspect the generated contact sheets and representative full-size PDF pages after substantive edits. Automated text-bound checks cannot replace visual review. Do not assume DOCX and PDF will paginate identically.

## Editing and scope

Title-page author, institution and supervisor details were not supplied and should be completed before submission. The report date is 14 November 2026 in the user's current client date context; experiment dates and software versions retain their recorded values.

The report separates final test performance from validation-only ablations, and explicitly labels the MPNet follow-up and Phase 6 analysis exploratory. The existing dataset-usage uncertainty remains unresolved. No article bodies are copied into this report directory, and publishing a report is not authorization to distribute corpus text or other restricted artifacts.

Academic bibliographic details were checked against primary papers, publisher records, ACL Anthology, arXiv and official model cards. The original project artifacts remain the source of truth for all experimental claims.
