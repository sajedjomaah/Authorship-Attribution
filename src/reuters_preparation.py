"""Audit Reuters C50 and prepare one metadata-selected 13-author experiment; never train."""
import html
import itertools
import json
from pathlib import Path
import re
import unicodedata
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse

from src.guardian_audit import sha, shingle_pairs
from src.guardian_preparation import normalize

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "audits/reuters_c50"
PREPARED = ROOT / "data/reuters_prepared"
SOURCE = AUDIT / "source/C50.zip"


def author_pattern(authors):
    names = [re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name) for name in authors]
    return re.compile(r"\b(?:" + "|".join(re.escape(name) for name in names) + r")\b", re.I)


def clean_text(text, names):
    """Remove reviewed contact suffixes, not generic 'By...' prose or genuine Reuters mentions."""
    changes, result = [], []
    # Every replacement requires an explicit semicolon; ordinary ampersands are untouched.
    entity = re.compile(r"&(?:amp|quot|apos|lt|gt|nbsp|#\d+|#x[0-9a-fA-F]+);")
    phone = re.compile(r"[+\d][\d ()+.-]{5,}\d")
    marker = re.compile(r"(?:^|[ \t]+)(?:--?|\(\(?)")
    for number, original in enumerate(text.splitlines(keepends=True), 1):
        line = entity.sub(lambda match: html.unescape(match.group()), original)
        reasons = ["decode_html_entity"] if line != original else []
        content = line.rstrip("\n")
        starts = [match.start() for match in marker.finditer(content)] + [0]
        # One reviewed wire footer lacks a dash or parenthesis before its contact label.
        starts += [match.start() for match in re.finditer(r"(?:^|[ \t]+)(?:Reuters\s+)?Air Cargo Newsroom\s+Tel", content, re.I)]
        for start in sorted(set(starts)):
            suffix = content[start:]
            opening = re.sub(r"^[ \t(\-]+", "", suffix)
            telephone = any(sum(char.isdigit() for char in match.group()) >= 7 for match in phone.finditer(suffix))
            contact_start = names.match(opening) or re.match(
                r"(?:Reuters\s+)?(?:[A-Za-z]+\s+){0,4}(?:news\s*(?:room|desk)|bureau)\b", opening, re.I)
            contact_email = re.match(r"[\w.+-]+@reuters\.com", opening, re.I)
            # A contact must begin at this exact marker. A later newsroom reference cannot erase prose.
            if (telephone and contact_start) or contact_email:
                currency = re.search(r"\(\s*\$[^)\n]{0,70}\)\s*$", suffix)
                keep_currency = currency.group() if currency else ""
                line = content[:start] + keep_currency + ("\n" if original.endswith("\n") else "")
                reasons.append("remove_contact_or_byline_suffix")
                break
        if re.fullmatch(r"[ \t(\-]*[+\d][\d ()+.-]{6,}\)*[.]?[ \t]*\n?", line) and sum(c.isdigit() for c in line) >= 7:
            line = "\n" if original.endswith("\n") else ""
            reasons.append("remove_phone_only_line")
        if line != original:
            changes.append(dict(line=number, reasons=";".join(reasons), original=original, replacement=line,
                                original_sha256=sha(original.encode()), replacement_sha256=sha(line.encode())))
        result.append(line)
    return "".join(result), changes


def read_records():
    """Verify archive CRC, read complete articles, and retain original bytes in the untouched ZIP."""
    records, transformations = [], []
    with zipfile.ZipFile(SOURCE) as archive:
        if archive.testzip() is not None:
            raise ValueError("Archive CRC check failed.")
        files = sorted(name for name in archive.namelist() if not name.endswith("/"))
        if any(len(name.split("/")) != 3 or name.split("/")[0] not in ["C50train", "C50test"] for name in files):
            raise ValueError("Unexpected archive layout; inspect rather than guess labels.")
        names = author_pattern(sorted({name.split("/")[1] for name in files}))
        for record_id in files:
            raw = archive.read(record_id)
            try:
                recovered, encoding = raw.decode("utf-8", errors="strict"), "utf-8"
            except UnicodeDecodeError:
                recovered, encoding = raw.decode("cp1252", errors="strict"), "cp1252"
            assert recovered.encode(encoding) == raw
            recovered = recovered.replace("\r\n", "\n").replace("\r", "\n")
            text, changes = clean_text(recovered, names)
            controls = sorted({ord(c) for c in text if (ord(c) < 32 and c not in "\n\t") or 127 <= ord(c) <= 159})
            record = dict(record_id=record_id, author=record_id.split("/")[1], original_partition=record_id.split("/")[0],
                raw_sha256=sha(raw), recovered_sha256=sha(recovered.encode()), clean_sha256=sha(text.encode()),
                normalized_sha256=sha(normalize(text).encode()), encoding=encoding, ascii_only=raw.isascii(),
                raw_author_name=bool(names.search(recovered)), raw_email=bool(re.search(r"[\w.+-]+@[\w.-]+", recovered)),
                raw_html_entity=bool(re.search(r"&(?:amp|quot|apos|lt|gt|nbsp|#\d+|#x[0-9a-fA-F]+);", recovered)),
                raw_html_tag=bool(re.search(r"<\s*/?\s*[A-Za-z][^>]*>", recovered)),
                malformed_filename=not bool(re.fullmatch(r"\d+newsML\.txt", record_id.split("/")[-1])),
                words=len(text.split()), chars=len(text), raw_words=len(recovered.split()), raw_chars=len(recovered),
                controls=",".join(map(str, controls)), replacement_characters=text.count("\ufffd"), empty=not text.strip(),
                html_like=bool(re.search(r"<\s*/?\s*[A-Za-z][^>]*>", text)),
                remaining_author_name=bool(names.search(text)), remaining_email=bool(re.search(r"[\w.+-]+@[\w.-]+", text)),
                transformed_lines=len(changes), text=text, recovered_text=recovered)
            records.append(record)
            transformations.extend(dict(record_id=record_id, **change) for change in changes)
    return pd.DataFrame(records), transformations


def exact_shingle_pairs(frame, text_column="text"):
    """Exact Guardian thresholds, accelerated by sparse shared-shingle counting (not approximate LSH)."""
    vocabulary, rows, columns, lengths = {}, [], [], []
    for index, text in enumerate(frame[text_column]):
        tokens = re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())
        shingles = set(zip(*(tokens[offset:] for offset in range(5))))
        lengths.append(len(shingles))
        for shingle in shingles:
            column = vocabulary.setdefault(shingle, len(vocabulary))
            rows.append(index)
            columns.append(column)
    incidence = sparse.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, columns)),
                                  shape=(len(frame), len(vocabulary)))
    common = sparse.triu(incidence @ incidence.T, k=1, format="coo")
    sizes = np.asarray(lengths)
    jaccard = common.data / (sizes[common.row] + sizes[common.col] - common.data)
    containment = common.data / np.minimum(sizes[common.row], sizes[common.col])
    chosen = (jaccard >= .8) | ((containment >= .9) & (common.data >= 50))
    output = []
    for left, right, count, jac, contain in zip(common.row[chosen], common.col[chosen], common.data[chosen], jaccard[chosen], containment[chosen]):
        a, b = frame.iloc[left], frame.iloc[right]
        output.append(dict(left=a.record_id, right=b.record_id, common_shingles=int(count), jaccard=float(jac),
            containment=float(contain), same_author=a.author == b.author, same_partition=a.original_partition == b.original_partition))
    return pd.DataFrame(output, columns=["left", "right", "common_shingles", "jaccard", "containment", "same_author", "same_partition"]).sort_values(["left", "right"]).reset_index(drop=True)


def apply_exclusions(records, pairs):
    """Preserve official partitions; quarantine cross-partition/cross-author reuse groups."""
    frame = records.copy()
    reasons = {row.record_id: [] for row in frame.itertuples()}
    parent = {record_id: record_id for record_id in frame.record_id}
    def find(record_id):
        while parent[record_id] != record_id:
            parent[record_id] = parent[parent[record_id]]
            record_id = parent[record_id]
        return record_id
    edges = list(zip(pairs.left, pairs.right))
    for column in ["raw_sha256", "recovered_sha256", "clean_sha256", "normalized_sha256"]:
        for _, group in frame.groupby(column):
            edges.extend(itertools.combinations(group.record_id, 2))
    for left, right in edges:
        a, b = sorted([find(left), find(right)])
        parent[b] = a
    frame["duplicate_group"] = frame.record_id.map(find)
    for row in frame.itertuples():
        for flag, reason in [(row.empty, "empty"), (bool(row.controls) or row.replacement_characters > 0, "invalid_characters"),
                             (row.html_like, "unresolved_html"), (row.remaining_author_name or row.remaining_email, "unresolved_identifying_metadata")]:
            if flag:
                reasons[row.record_id].append(reason)
    for _, group in frame.groupby("duplicate_group"):
        if len(group) == 1:
            continue
        if group.author.nunique() > 1 or group.original_partition.nunique() > 1:
            for record_id in group.record_id:
                reasons[record_id].append("cross_author_or_official_partition_reuse")
        else:
            eligible = sorted(record_id for record_id in group.record_id if not reasons[record_id])
            keep = eligible[0] if eligible else None
            for record_id in group.record_id:
                if record_id != keep:
                    reasons[record_id].append("redundant_within_official_partition")
    frame["exclusion_reasons"] = frame.record_id.map(lambda record_id: ";".join(reasons[record_id]))
    frame["usable"] = frame.exclusion_reasons.eq("")
    return frame


def select_authors_and_split(records):
    """Apply the written metadata-only policy and derive validation solely from original training."""
    counts = pd.crosstab(records.loc[records.usable, "author"], records.loc[records.usable, "original_partition"])
    counts = counts.reindex(index=sorted(records.author.unique()), columns=["C50train", "C50test"], fill_value=0)
    counts["complete"] = counts.eq(50).all(axis=1)
    counts["minimum_usable_partition"] = counts[["C50train", "C50test"]].min(axis=1)
    counts["total_usable"] = counts.C50train + counts.C50test
    complete = counts.index[counts.complete].tolist()
    remaining = counts.loc[~counts.complete & counts.minimum_usable_partition.ge(20)].sort_values(
        ["minimum_usable_partition", "total_usable"], ascending=[False, False], kind="stable").index.tolist()
    selected = (complete + remaining)[:13]
    if len(selected) != 13:
        raise ValueError("Fewer than 13 eligible authors; do not fabricate missing samples.")
    counts["selected"] = counts.index.isin(selected)
    pool = records.loc[records.usable & records.author.isin(selected)].sort_values("record_id").copy()
    pool["split"] = "test"
    rng = np.random.default_rng(42)
    for author in sorted(selected):
        ids = pool.loc[pool.author.eq(author) & pool.original_partition.eq("C50train"), "record_id"].sort_values().to_numpy()
        shuffled = ids[rng.permutation(len(ids))]
        pool.loc[pool.record_id.isin(shuffled[:10]), "split"] = "validation"
        pool.loc[pool.record_id.isin(shuffled[10:]), "split"] = "train"
    pool["experiment"] = "Reuters13"
    return pool.reset_index(drop=True), counts


def verify_splits(pool, pairs):
    if len(pool.author.unique()) != 13 or not pool.record_id.is_unique:
        raise ValueError("Expected 13 authors and one assignment per retained document.")
    assert pool.loc[pool.split.eq("test"), "original_partition"].eq("C50test").all()
    assert pool.loc[pool.split.ne("test"), "original_partition"].eq("C50train").all()
    assert pool.groupby("split").author.nunique().eq(13).all()
    assert pool.groupby("author").split.apply(lambda values: (values == "validation").sum()).eq(10).all()
    for column in ["raw_sha256", "recovered_sha256", "clean_sha256", "normalized_sha256", "duplicate_group"]:
        assert pool.groupby(column).split.nunique().max() == 1
    assignments = pool.set_index("record_id").split
    assert not any(left in assignments and right in assignments and assignments[left] != assignments[right]
                   for left, right in zip(pairs.left, pairs.right))
    assert all(sha(row.text.encode()) == row.clean_sha256 for row in pool.itertuples())


def prepare():
    """Write Reuters metadata and local-only texts; no Guardian artifacts or classifiers are touched."""
    archive_hash = sha(SOURCE.read_bytes())
    provenance = json.loads((AUDIT / "provenance.json").read_text())
    assert archive_hash == provenance["archive_sha256"]
    print("Reading and cleaning all 5,000 source articles...", flush=True)
    records, changes = read_records()
    assert len(records) == 5000 and records.author.nunique() == 50
    assert pd.crosstab(records.author, records.original_partition).eq(50).all().all()
    tables = AUDIT / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    print("Exact 5-shingle comparison on original recovered texts...", flush=True)
    recovered_pairs = exact_shingle_pairs(records, "recovered_text")
    print("Exact 5-shingle comparison after metadata cleaning...", flush=True)
    cleaned_pairs = exact_shingle_pairs(records, "text")
    pairs = pd.concat([recovered_pairs, cleaned_pairs]).drop_duplicates(["left", "right"]).reset_index(drop=True)
    # Confirm the optimized implementation against the unchanged Guardian reference on real samples.
    sample = records.iloc[:80]
    reference = shingle_pairs(sample.assign(topic=sample.original_partition), .8)
    optimized = exact_shingle_pairs(sample)
    assert set(zip(reference.left, reference.right)) == set(zip(optimized.left, optimized.right))
    decisions = apply_exclusions(records, pairs)
    pool, eligibility = select_authors_and_split(decisions)
    verify_splits(pool, pairs)
    second_pool, _ = select_authors_and_split(decisions)
    pd.testing.assert_frame_equal(pool, second_pool)
    for filename, frame in [("near_duplicates_recovered.csv", recovered_pairs), ("near_duplicates_cleaned.csv", cleaned_pairs)]:
        frame.to_csv(tables / filename, index=False)
    reviews = pairs.copy()
    lookup = records.set_index("record_id")
    reviews["assessment"] = ["confirmed_exact_clean_text" if lookup.loc[a, "clean_sha256"] == lookup.loc[b, "clean_sha256"]
        else "confirmed_normalized_repeat" if lookup.loc[a, "normalized_sha256"] == lookup.loc[b, "normalized_sha256"]
        else "substantial_lexical_reuse_risk_not_proof_of_identical_article" for a, b in zip(reviews.left, reviews.right)]
    reviews.to_csv(tables / "duplicate_reviews.csv", index=False)
    for column in ["raw_sha256", "recovered_sha256", "clean_sha256", "normalized_sha256"]:
        records.loc[records.duplicated(column, keep=False)].drop(columns=["text", "recovered_text"]).to_csv(tables / f"duplicates_{column}.csv", index=False)
    metadata = decisions.drop(columns=["text", "recovered_text"])
    metadata["selected_author"] = metadata.author.isin(pool.author.unique())
    metadata["primary_included"] = metadata.record_id.isin(pool.record_id)
    metadata.to_csv(tables / "record_decisions.csv", index=False)
    records[["record_id", "raw_author_name", "raw_email", "raw_html_entity", "raw_html_tag", "malformed_filename"]].to_csv(tables / "original_metadata_flags.csv", index=False)
    pd.crosstab(records.author, records.original_partition).to_csv(tables / "original_author_partition_counts.csv")
    records.groupby("original_partition")[["raw_words", "raw_chars"]].describe().to_csv(tables / "original_length_statistics.csv")
    records.groupby("author")[["raw_words", "raw_chars"]].describe().to_csv(tables / "original_lengths_by_author.csv")
    eligibility.to_csv(PREPARED / "diagnostics/author_eligibility.csv")
    pd.crosstab(pool.author, pool.split).reindex(columns=["train", "validation", "test"]).to_csv(PREPARED / "diagnostics/author_split_counts.csv")
    pool.groupby("split")[["words", "chars"]].describe().to_csv(PREPARED / "diagnostics/length_statistics.csv")
    local = PREPARED / "local"
    local.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(changes).to_json(local / "exact_transformations.jsonl", orient="records", lines=True, force_ascii=False)
    public_changes = pd.DataFrame(changes).drop(columns=["original", "replacement"])
    public_changes.to_csv(PREPARED / "diagnostics/transformations.csv", index=False)
    pool[["record_id", "author", "original_partition", "raw_sha256", "clean_sha256", "normalized_sha256", "words", "chars", "text"]].to_json(
        local / "primary_document_pool.jsonl", orient="records", lines=True, force_ascii=False)
    columns = ["record_id", "author", "original_partition", "duplicate_group", "raw_sha256", "clean_sha256", "normalized_sha256", "words", "chars", "split", "experiment"]
    manifest_path = PREPARED / "manifests/reuters_13.csv"
    pool[columns].to_csv(manifest_path, index=False)
    labels = sorted(pool.author.unique())
    (PREPARED / "author_labels.json").write_text(json.dumps({name: index for index, name in enumerate(labels)}, indent=2) + "\n")
    summary = dict(status="prepared_not_trained", archive_sha256=archive_hash, original_articles=len(records), original_authors=50,
        original_partition_counts=records.original_partition.value_counts().to_dict(), encoding_counts=records.encoding.value_counts().to_dict(),
        ascii_only_articles=int(records.ascii_only.sum()),
        original_metadata_flags={column: int(records[column].sum()) for column in ["raw_author_name", "raw_email", "raw_html_entity", "raw_html_tag", "malformed_filename"]}, empty_articles=int(records["empty"].sum()), invalid_control_articles=int(records.controls.ne("").sum()),
        html_like_articles=int(records.html_like.sum()), remaining_author_name_articles=int(records.remaining_author_name.sum()),
        remaining_email_articles=int(records.remaining_email.sum()), articles_transformed=int(records.transformed_lines.gt(0).sum()), transformed_lines=len(changes),
        recovered_near_duplicate_pairs=len(recovered_pairs), cleaned_near_duplicate_pairs=len(cleaned_pairs),
        cross_partition_reuse_pairs=int((~pairs.same_partition).sum()), cross_author_reuse_pairs=int((~pairs.same_author).sum()),
        decision_counts=decisions.exclusion_reasons.replace("", "usable").value_counts().to_dict(),
        complete_usable_authors=int(eligibility.complete.sum()), selected_authors=labels, selected_articles=len(pool),
        split_counts=pool.split.value_counts().to_dict(), seed=42, topic_metadata="CCAT umbrella provenance only; no article topic labels supplied",
        optimized_duplicate_check="Exact sparse counts; matched unchanged Guardian reference on 80 real records",
        split_reproducibility="Two independent deterministic allocations matched exactly", model_training_performed=False,
        artifact_sha256={str(path.relative_to(PREPARED)): sha(path.read_bytes()) for path in [manifest_path, local / "primary_document_pool.jsonl"]},
        preparation_code_sha256=sha(Path(__file__).read_bytes()), policy_sha256=sha((PREPARED / "preparation_policy.json").read_bytes()))
    assert sha(SOURCE.read_bytes()) == archive_hash
    (PREPARED / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def download_source():
    """Fetch the official, hash-pinned archive and cache documentation locally."""
    from datetime import datetime, timezone
    import requests
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00217/C50.zip"
    expected = "d1de4af0f439c9ffd097dc30ea15fb22cb015e1cbfde986bb5da0622904dbd0d"
    source = SOURCE.parent
    source.mkdir(parents=True, exist_ok=True)
    if SOURCE.exists():
        assert sha(SOURCE.read_bytes()) == expected, "Existing source changed; stop rather than overwrite."
        assert (AUDIT / "provenance.json").exists(), "Source exists without provenance; inspect manually."
        return
    temporary = source / "C50.download.tmp"
    with requests.get(url, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        with temporary.open("wb") as output:
            for block in response.iter_content(1024 * 1024):
                output.write(block)
    assert sha(temporary.read_bytes()) == expected, "UCI archive differs from the reviewed snapshot."
    with zipfile.ZipFile(temporary) as archive:
        assert archive.testzip() is None
    temporary.replace(SOURCE)
    for filename, address in [("uci_dataset.json", "https://archive.ics.uci.edu/api/dataset?id=217"),
        ("uci_page.html", "https://archive.ics.uci.edu/dataset/217/reuter+50+50"),
        ("cc_by_4.html", "https://creativecommons.org/licenses/by/4.0/legalcode.en")]:
        response = requests.get(address, timeout=30)
        response.raise_for_status()
        (source / filename).write_bytes(response.content)
    provenance = dict(source_url=url, dataset_page="https://archive.ics.uci.edu/dataset/217/reuter+50+50",
        downloaded_utc=datetime.now(timezone.utc).isoformat(), archive_bytes=SOURCE.stat().st_size,
        archive_sha256=expected, zip_crc_check="passed", published_license="CC BY 4.0 on UCI; retain attribution and modification notices. Article bodies remain local in this phase.")
    (AUDIT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
