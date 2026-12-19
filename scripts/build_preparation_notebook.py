"""Build the Task 02 notebook structure; execute it separately to create outputs."""
import json
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description="Development only: rebuild notebook structure and clear saved outputs.")
parser.add_argument("--overwrite", action="store_true", help="Explicitly replace the historical preparation notebook.")
args = parser.parse_args()
if not args.overwrite:
    parser.error("Development-only generator. Use --overwrite only when intentionally rebuilding the notebook; normal users should execute it instead.")

cells = []


def md(text):
    cells.append(dict(cell_type='markdown', id=f'prep-{len(cells):02d}', metadata={}, source=text.splitlines(keepends=True)))


def code(text):
    cells.append(dict(cell_type='code', id=f'prep-{len(cells):02d}', metadata={},
                      source=text.splitlines(keepends=True), execution_count=None, outputs=[]))


md('''# 02 - Data preparation and experimental protocols

**Authorship Attribution: Stylometric Features vs. Embeddings**

This notebook prepares a reproducible, locally stored dataset and proposes two experimental protocols for review. No models are trained. Run cells from top to bottom using the cached archive from Task 01; no download is performed. The original files are never overwritten.

The candidate is Politics training / UK validation / World testing. Rather than force ten authors, we apply an explicit minimum-support rule and report the resulting authors. Society remains in the opinion-data diagnostics; Books is excluded as a different genre. All decisions concern source quality and design, never classification results.''')
md('''## 1. Setup and fixed policy

The recovery policy is strict UTF-8 first, then strict Windows-1252 if UTF-8 fails. ASCII is compatible with both. The fallback is supported by observed pound-sign, en-dash, ellipsis, and middle-dot bytes, but the historical encoding is not documented. Both paths must round-trip to the original bytes before newline normalization.

Use every line. Preserve case, punctuation, spelling, and spacing; normalize only CRLF/CR to LF. Internal SUB (`0x1A`) characters are irreversible source corruption, not end-of-file markers in these texts. Quarantine records with unresolved controls or replacement characters from primary modeling, with no guessed substitutions.

Exact and near-duplicate decisions are based on full-text comparison. Collapse confirmed same-topic copies using the lexicographically first eligible file path. Quarantine entire cross-topic/composite groups because moving them between holdouts would invalidate topic separation. Newly detected candidates are quarantined pending individual review.''')
code('''from pathlib import Path
import sys
import json
import pandas as pd
from IPython.display import display, Image

# Allow execution from either the project root or notebooks/.
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents]
            if (p / "src/guardian_preparation.py").exists())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.guardian_preparation import prepare, recover_records, validate, SOURCE, OUT, MIN_SUPPORT, SEED

print("Policy: 02-v1; seed:", SEED)
print("Primary eligibility: at least", MIN_SUPPORT, "clean documents in each of Politics, UK, World")
print("No network retrieval or classifier training.")''')
md('''## 2. Recover texts and persist diagnostics

The pipeline verifies the archive against the audit hash, recovers full texts, reruns exhaustive lexical comparisons, applies the recorded decisions, and builds both manifests. A minimum of three documents per author per split is a pragmatic floor for an exploratory protocol, not a claim of sufficient statistical power. We also show a five-document sensitivity screen instead of choosing exactly ten authors.

Text-bearing outputs stay in ignored `data/guardian_prepared/local/`; record-level diagnostics and manifests contain identifiers and hashes, not article bodies. Pairwise checks can take a few minutes.''')
code('''summary = prepare()
DIAG = OUT / "diagnostics"
decisions = pd.read_csv(DIAG / "record_decisions.csv", keep_default_na=False)
reviews = pd.read_csv(DIAG / "duplicate_reviews.csv")
coverage = pd.read_csv(DIAG / "clean_author_topic_counts.csv", index_col=0)
eligibility = pd.read_csv(DIAG / "author_eligibility.csv", index_col=0)
print("Verified source SHA-256:", summary["archive_sha256"])
display(pd.Series(summary["encoding_counts"], name="Files").to_frame())
display(pd.read_csv(DIAG / "legacy_byte_evidence.csv"))
display(pd.Series({key: summary[key] for key in ["records", "truncated_files_recovered",
    "unknown_character_files", "unknown_character_opinion_files", "clean_opinion_records"]}, name="Count").to_frame())''')
md('''## 3. Recovery diagnostics and excluded records

Recovery counts compare full decoded files against the original loader's first line. Byte-decoding changes can alter token boundaries, so word differences are descriptive. Unknown characters cannot be restored with certainty: they remain in the local recovered snapshot and prevent primary eligibility.

Exclusion reasons may overlap. The following table lists all records excluded from the clean opinion pool, including Books, so reason totals should not be added as disjoint counts.''')
code('''display(decisions.loc[decisions["multiline_content"],
    ["record_id", "encoding", "upstream_words", "words", "recovered_words", "exclusion_reasons"]])
display(decisions["exclusion_reasons"].replace("", "retained_clean_opinion").value_counts().rename("Records").to_frame())
display(decisions.loc[~decisions["clean_opinion_eligible"],
    ["record_id", "topic", "sub_count", "exclusion_reasons"]])''')
md('''## 4. Duplicate adjudication

The Task 01 candidates were inspected using their full article beginnings and token differences. Mary Riddell and Zoe Williams have identical same-topic copies; Simon Hoggart's repeat spans Society and UK. Hugo Young's Politics/Society article differs mainly in hyphenation and spacing. Nick Cohen's UK pair has small punctuation/spacing differences. Catherine Bennett's shorter World text is embedded in a longer UK composite. These are source reuse risks regardless of author identity.

The saved review table includes alignment scores and decision rationales without republishing excerpts. Quarantine cross-topic groups conservatively rather than inventing source URLs or deciding which category is correct.''')
code('''display(reviews)
display(decisions.loc[decisions["exclusion_reasons"].str.contains("duplicate|redundant"),
    ["record_id", "duplicate_group", "exclusion_reasons"]])''')
md('''## 5. Clean opinion coverage and the proposed ten-author protocol

Inspect all four opinion topics after exclusions. Eligibility for the primary P/UK/W protocol depends only on those three categories; missing Society support does not exclude an otherwise eligible author. Society is not silently pooled into A because that would give A a different document pool from B.

There is no provided ten-author list or principled reason to select exactly ten. Compare support >=3 and >=5 in each required category and retain the authors passing the fixed primary floor. Low support remains a prominent limitation.''')
code('''display(coverage)
display(eligibility)
print("Final proposed authors:")
for author in summary["final_authors"]:
    print(" -", author)
print("Five-document sensitivity authors:", summary["eligible_min5_authors"])
display(pd.Series(summary["clean_topic_counts"], name="Clean opinion records").to_frame())''')
md('''## 6. Experiment B: topic-held-out attribution

**Train = Politics; validation = UK; test = World.** The eligible P/UK/W pool is used in full after quality filtering. The manifests retain original file identifiers, duplicate group identifiers, and raw/recovered text hashes.

UK is a domain-held-out tuning set. World is reserved for final evaluation; its labels are used here only for coverage checks. Selecting this protocol using metadata and quality checks does not constitute model selection on test performance.

Because A and B share documents with different roles, freeze both experiments' modeling choices and hyperparameter search spaces before evaluating either test. Do not use A results to revise B after seeing overlapping World documents, or vice versa.''')
code('''b = pd.read_csv(OUT / "manifests/experiment_B.csv")
display(pd.crosstab(b["author"], b["split"]))
display(pd.crosstab(b["topic"], b["split"]))
print("Experiment B split sizes:", b["split"].value_counts().to_dict())''')
md('''## 7. Experiment A: standard mixed-topic attribution with matched quantities

A uses **exactly the same documents and authors as B**, randomly assigning within each author at seed 42. It uses B's exact per-author train/validation/test quotas rather than a conventional 60/20/20 ratio. This controls sample quantity and label priors across experiments without discarding further documents. Topic is not a stratification variable in A.

This is a matched-size standard split. The test documents differ between experiments; they are not paired tests on identical articles, and the two experiments are not independent datasets. Topic proportions, train/test text lengths, and time may still differ. Shared source documents across A and B are intentional; documents never cross splits within an experiment. All future methods must use the same frozen manifest for each experiment.''')
code('''a = pd.read_csv(OUT / "manifests/experiment_A.csv")
display(pd.crosstab(a["author"], a["split"]))
display(pd.crosstab(a["topic"], a["split"]))
display(pd.concat([a, b]).groupby(["experiment", "split"])[["words", "chars"]]
        .agg(["count", "median", "mean"]).round(2))
display(Image(filename=str(OUT / "figures/topic_split_counts.png")))''')
md('''## 8. Reproducibility and leakage assertions

Assert identical pools and per-author quotas, unique assignments, source integrity, all candidate authors in every split, no retained unresolved characters, and zero detected duplicate/hash groups crossing splits. B must have disjoint topic sets. The manifests and raw hash are saved for all subsequent models.

These checks cover detected lexical reuse, not all semantic paraphrases, shared events, or possible pretrained-encoder exposure. Split before any chunking and fit all learned preprocessing on training data only.''')
code('''# Reload local text data solely for validation; never display article bodies.
recovered = pd.read_json(OUT / "local/recovered_records.jsonl", lines=True, keep_default_dates=False)
pool = pd.read_json(OUT / "local/primary_document_pool.jsonl", lines=True, keep_default_dates=False)
assert set(pool["record_id"]) == set(a["record_id"]) == set(b["record_id"])
# Reattach text/diagnostics to manifests, preserving their saved split assignments.
def attach(manifest):
    return manifest[["record_id", "split", "experiment"]].merge(
        recovered, on="record_id", how="left", validate="one_to_one")
checks = validate(recovered, reviews, attach(a), attach(b))
assert checks == summary["checks"]
assert len(set(a["author"])) == len(summary["final_authors"])
assert not set(a["topic"]) - {"Politics", "UK", "World"}
assert (pd.crosstab(a["split"], a["topic"]) > 0).all().all()
display(pd.Series(checks, name="Validation result").to_frame())
print("All protocol assertions passed.")
print("Manifest SHA-256 hashes:")
display(pd.Series(summary["artifact_sha256"], name="SHA-256").to_frame())''')
md('''## 9. Recommendation and limitations

Recommend this matched-size, metadata-defined protocol for review, with the actual eligible author set rather than a forced ten-author subset. It is an exploratory benchmark: small validation/test cells cannot support precise per-author conclusions. The >=5 sensitivity subset is reported, not silently substituted.

Society remains available in the cleaned opinion diagnostics for a separately specified extension. It is not part of the primary three-topic document pool. Quarantine costs data but avoids unsupported repairs and topic relabeling. No author or document is selected using classifier scores.

Archive history, exact historical encoding, publication dates, source URLs, topic ambiguity, editorial effects, and undetected semantic overlap remain limitations. Match training quantities does not fully isolate topic causally. Report macro metrics, per-author support and uncertainty later; do not tune on World results. Cross-topic performance alone cannot prove that a model encodes pure writing style.

The dataset's article license remains unresolved. Keep local recovered text out of version control and clarify permitted research/model use before training or redistribution. No original data was deleted, no models trained, no README changed, and no commits made. **Stop here for protocol review.**''')
code('''display(pd.Series({"Clean opinion records (four topics)": summary["clean_opinion_records"],
    "Society records reserved for later protocol": summary["society_diagnostic_only"],
    "Primary P/UK/W document pool": summary["primary_pool_records"],
    "Eligible authors": len(summary["final_authors"])}, name="Final count").to_frame())
print("Primary artifact directory:", OUT.relative_to(ROOT))
print("Prepared protocol only; awaiting review before modeling.")''')

notebook = dict(cells=cells, metadata=dict(
    kernelspec=dict(display_name='Python 3', language='python', name='python3'),
    language_info=dict(name='python',version='3.11.4')), nbformat=4, nbformat_minor=5)
path = Path(__file__).resolve().parents[1] / 'notebooks/02_data_preparation.ipynb'
path.write_text(json.dumps(notebook,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
print(path)
