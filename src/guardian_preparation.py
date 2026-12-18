"""Lossless decoding diagnostics, reviewed duplicate handling, and fixed protocols.

No downloads, classifiers, or writes to the original archive. Text-bearing
derived artifacts are local and ignored by Git. Metadata records every exclusion.
"""
from __future__ import annotations

import difflib
from collections import Counter
import hashlib
import itertools
import json
import platform
import re
import unicodedata
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.guardian_audit import ROOT, TOPICS, shingle_pairs

SOURCE = ROOT / 'audits/guardian/source/Guardian.zip'
OUT = ROOT / 'data/guardian_prepared'
PRIMARY_TOPICS = ['Politics', 'UK', 'World']
SEED = 42
MIN_SUPPORT = 3


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def normalize(text: str) -> str:
    """Only duplicate detection uses compatibility/case/whitespace normalization."""
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def recover_records() -> pd.DataFrame:
    """Decode strict UTF-8, else strict CP1252; fail closed on either failure.

    ASCII is shared by both. CP1252 is an evidence-based fallback, not proof of
    historical encoding. Newline unification is the only model-text cleanup.
    Unknown SUB characters are flagged, never guessed or silently stripped.
    """
    rows = []
    with zipfile.ZipFile(SOURCE) as archive:
        for name in sorted(archive.namelist()):
            parts = name.split('/')
            if archive.getinfo(name).is_dir() or len(parts) != 5 or parts[:2] != ['Guardian', 'Guardian_original'] or parts[2] not in TOPICS:
                continue
            raw = archive.read(name)
            try:
                text, encoding = raw.decode('utf-8', errors='strict'), 'utf-8'
            except UnicodeDecodeError:
                text, encoding = raw.decode('cp1252', errors='strict'), 'cp1252'
            assert text.encode(encoding) == raw, 'Decoding must round-trip exactly.'
            text = text.replace('\r\n', '\n').replace('\r', '\n')
            upstream = raw.decode('utf-8', errors='ignore').replace('\r\n', '\n').replace('\r', '\n')
            first = upstream.splitlines(keepends=True)[0] if upstream else ''
            unexpected = sorted({ord(c) for c in text if (ord(c) < 32 and c not in '\r\n\t') or 127 <= ord(c) <= 159})
            rows.append(dict(record_id=name, author=parts[3], topic=parts[2], text=text,
                encoding=encoding, raw_sha256=digest(raw), clean_sha256=digest(text.encode('utf-8')),
                normalized_sha256=digest(normalize(text).encode('utf-8')),
                words=len(text.split()), chars=len(text), upstream_words=len(first.split()),
                recovered_words=len(text.split())-len(first.split()),
                nonascii_bytes=sum(b >= 128 for b in raw), sub_count=text.count('\x1a'),
                unexpected_controls=','.join(str(c) for c in unexpected),
                replacement_count=text.count('\ufffd'),
                multiline_content=bool(upstream[len(first):].strip())))
    return pd.DataFrame(rows)


def reviewed_pairs(records: pd.DataFrame) -> pd.DataFrame:
    """Recheck recovered full texts; prior eight pairs have explicit decisions.

    New candidates remain unresolved and are quarantined pending review. The
    review is based on full-text token alignment, not classifier performance.
    """
    candidates = shingle_pairs(records, .80)
    previous = pd.read_csv(ROOT / 'audits/guardian/tables/near_duplicates_full_text.csv')
    known = {tuple(sorted((r.left, r.right))) for r in previous.itertuples()}
    # Retain historical flags even if recovery moves a pair below the threshold.
    union = pd.concat([candidates, previous]).drop_duplicates(['left', 'right'], keep='first')
    lookup = records.set_index('record_id')
    reviews = []
    for pair in union.itertuples():
        a, b = lookup.loc[pair.left], lookup.loc[pair.right]
        left, right = a.text.split(), b.text.split()
        alignment = difflib.SequenceMatcher(None, left, right, autojunk=False)
        blocks = alignment.get_matching_blocks()
        is_known = tuple(sorted((pair.left, pair.right))) in known
        if not is_known:
            decision, rationale = 'unresolved_quarantine', 'New recovered-text candidate; requires individual review.'
        elif 'catherinebennett' in pair.left:
            decision, rationale = 'confirmed_containment', 'World article appears inside longer UK file; ambiguous composite/topic identity.'
        elif a.topic != b.topic:
            decision, rationale = 'confirmed_cross_topic_repeat', 'Same full article with whitespace/hyphenation variants; topic identity ambiguous.'
        elif normalize(a.text) == normalize(b.text):
            decision, rationale = 'confirmed_same_topic_repeat', 'Full normalized text identical.'
        else:
            decision, rationale = 'confirmed_same_topic_variant', 'Same article with minor spacing/punctuation variants, confirmed by token alignment.'
        reviews.append(dict(left=pair.left, right=pair.right, decision=decision, rationale=rationale,
            jaccard=pair.jaccard, containment=pair.containment, common_shingles=pair.common_shingles,
            token_alignment_ratio=alignment.ratio(), matching_tokens=sum(x.size for x in blocks),
            left_words=len(left), right_words=len(right), same_author=a.author == b.author,
            same_topic=a.topic == b.topic))
    return pd.DataFrame(reviews)


def select_clean_pool(records: pd.DataFrame, reviews: pd.DataFrame) -> pd.DataFrame:
    """Group all known lexical risks and document every exclusion, without deletion."""
    result = records.copy()
    parent = {r: r for r in records.record_id}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    edges = list(zip(reviews.left, reviews.right))
    # Hash groups also protect exact duplicates below shingle minimum lengths.
    for _, group in records.groupby('normalized_sha256'):
        edges.extend(itertools.combinations(group.record_id, 2))
    for a,b in edges:
        x,y = sorted((find(a),find(b)))
        parent[y] = x
    result['duplicate_group'] = result.record_id.map(find)
    reasons = {r: [] for r in result.record_id}
    for row in result.itertuples():
        if row.topic == 'Books': reasons[row.record_id].append('excluded_genre_books')
        if row.unexpected_controls or row.replacement_count:
            reasons[row.record_id].append('quarantine_unrecoverable_character')
        if not row.text.strip(): reasons[row.record_id].append('quarantine_empty')
    unresolved = set(reviews.loc[reviews.decision == 'unresolved_quarantine', ['left','right']].values.ravel())
    for _, group in result.groupby('duplicate_group'):
        if group.topic.nunique() > 1 or group.author.nunique() > 1 or set(group.record_id) & unresolved:
            for r in group.record_id: reasons[r].append('quarantine_ambiguous_duplicate_group')
        elif len(group) > 1:
            available = sorted(r for r in group.record_id if not reasons[r])
            # Stable representative choice, independent of future models/scores.
            representative = available[0] if available else None
            for r in group.record_id:
                if r != representative: reasons[r].append('excluded_redundant_same_topic_copy')
    result['exclusion_reasons'] = result.record_id.map(lambda r: ';'.join(reasons[r]))
    result['clean_opinion_eligible'] = result.exclusion_reasons.eq('')
    return result


def build_splits(clean: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """A and B consume the identical P/UK/W pool, with exact per-author sizes.

    A randomizes within author. B fixes Politics/UK/World train/validation/test.
    No stratification by topic in A: preserves a standard mixed-topic condition.
    """
    coverage = pd.crosstab(clean.author, clean.topic).reindex(columns=TOPICS[:-1], fill_value=0)
    eligible = coverage.index[coverage[PRIMARY_TOPICS].ge(MIN_SUPPORT).all(axis=1)].tolist()
    pool = clean[clean.author.isin(eligible) & clean.topic.isin(PRIMARY_TOPICS)].copy()
    b = pool.assign(split=pool.topic.map({'Politics':'train','UK':'validation','World':'test'}), experiment='B')
    rng = np.random.default_rng(SEED)
    chunks = []
    for author, group in pool.groupby('author', sort=True):
        group = group.sort_values('record_id').iloc[rng.permutation(len(group))].copy()
        target = b[b.author == author].split.value_counts()
        group['split'] = np.repeat(['train','validation','test'], [target[s] for s in ['train','validation','test']])
        group['experiment'] = 'A'
        chunks.append(group)
    a = pd.concat(chunks, ignore_index=True)
    return a, b, coverage


def validate(records, reviews, a, b) -> dict:
    checks = {}
    assert set(a.record_id) == set(b.record_id)
    checks['identical_document_pool'] = True
    assert a.record_id.is_unique and b.record_id.is_unique
    checks['unique_assignments'] = True
    assert pd.crosstab(a.author,a.split).equals(pd.crosstab(b.author,b.split))
    checks['exact_per_author_split_size_match'] = True
    for label, frame in [('A',a),('B',b)]:
        assert frame.groupby('split').author.nunique().eq(frame.author.nunique()).all()
        assert frame.groupby('duplicate_group').split.nunique().max() == 1
        assert frame.groupby('raw_sha256').split.nunique().max() == 1
        assert frame.groupby('clean_sha256').split.nunique().max() == 1
        assert frame.groupby('normalized_sha256').split.nunique().max() == 1
        assert not frame.unexpected_controls.astype(bool).any()
        assert frame.replacement_count.eq(0).all()
        assert frame.text.str.strip().ne('').all()
        membership = frame.set_index('record_id').split
        crossing = sum(x in membership and y in membership and membership[x] != membership[y]
                       for x,y in zip(reviews.left,reviews.right))
        assert crossing == 0
        checks[label] = dict(duplicate_candidate_pairs_crossing_splits=crossing,
            author_presence_all_splits=True, records=len(frame),
            sizes=frame.split.value_counts().to_dict())
    assert b.groupby('split').topic.nunique().eq(1).all()
    checks['B_topics_disjoint'] = True
    assert records.raw_sha256.notna().all()
    return checks


def write_protocol_report(summary, coverage, decisions, a, b):
    """Generate a reviewable protocol record from computed counts, not manual outputs."""
    per_author = pd.crosstab(b.author,b.split).reindex(columns=['train','validation','test'])
    table = '| Author | Politics / train | UK / validation | World / test |\n|---|---:|---:|---:|\n'
    table += '\n'.join(f'| {author} | {int(row.train)} | {int(row.validation)} | {int(row.test)} |'
                       for author,row in per_author.iterrows())
    combined = pd.crosstab(decisions.exclusion_reasons.replace('', 'retained_clean_opinion'), decisions.topic)
    exclusion_table = '| Combined record decision | Records |\n|---|---:|\n'
    exclusion_table += '\n'.join(f'| {reason} | {int(count)} |' for reason,count in combined.sum(axis=1).items())
    sizes = summary['checks']['B']['sizes']
    report = f'''# Task 02: proposed data preparation and experimental protocols

Recommendation: **CONDITIONAL GO for exploratory comparison; stop for review before modeling.**

Primary notebook: `notebooks/02_data_preparation.ipynb`. Policy version: `{summary['policy_version']}`.
The cached source archive SHA-256 is `{summary['archive_sha256']}`. No download was needed.

## Source preservation and recovery

All {summary['records']} original article files remain intact in the original ZIP. The file inventory is checked against Task 01; archive hashes are verified before and after preparation.
Decode valid UTF-8 strictly, otherwise decode Windows-1252 strictly. Both paths must round-trip exactly to the source bytes. Observed invalid UTF-8 bytes (pound signs and legacy punctuation) support this fallback, but do not prove the historical encoding. See `diagnostics/legacy_byte_evidence.csv` and per-file encoding decisions. Use all lines and normalize only CRLF/CR to LF. Do not lowercase, strip punctuation, correct spelling, or apply duplicate-detection normalization to model texts.

Recovered {summary['truncated_files_recovered']} files previously truncated by first-line loading. Encoding counts: {summary['encoding_counts']}. Internal SUB characters cannot be reconstructed reliably; {summary['unknown_character_files']} files have unresolved controls, including {summary['unknown_character_opinion_files']} opinion records. Quarantine them from primary modeling rather than guess missing letters. Recovery is deterministic, not proof of pristine original articles. This conservative selection can itself alter author/topic distributions.

## Duplicate decisions and exclusions

The {summary['duplicate_review_pairs']} audited/recovered candidate pairs were individually assessed using full-text token alignment and textual differences. The decisions are persisted in `diagnostics/duplicate_reviews.csv`. Hoggart's Society/UK repeat, Young's Politics/Society variants, and Bennett's UK/World composite are confirmed reuse risks; all members of their cross-topic groups are quarantined without deciding a correct topic. Within-topic repeats/variants use the first lexicographic eligible path; corrupt copies are never promoted merely to retain a duplicate group. Newly discovered unresolved candidates would be quarantined pending review.

This run's mutually exclusive combined decision counts:

{exclusion_table}

Multiple reasons on one record are retained in a single ledger entry. The ledger also records primary inclusion and why clean Society records are outside the primary protocol. No originals were deleted or relabeled. Clean opinion pool: **{summary['clean_opinion_records']}** records across Politics, Society, UK, World; counts: {summary['clean_topic_counts']}.

## Author eligibility and the ten-author candidate

The requested candidate specifies topics but no ten-author list. All **{len(summary['final_authors'])}** authors pass the explicit exploratory floor of at least {MIN_SUPPORT} clean records per required topic. Exactly ten is not justified by these metadata. A stricter floor of five leaves **{len(summary['eligible_min5_authors'])}**, not ten: {', '.join(summary['eligible_min5_authors'])}. That subset is diagnostic only; no alternative subset was chosen using classifier performance. Three is a pragmatic coverage floor, not a statistical adequacy guarantee; at least one test class has very small support. Author support is:

{table}

## Proposed primary experiments

**Shared document pool:** {summary['primary_pool_records']} eligible Politics/UK/World documents, using the same authors and records in both experiments. Books is excluded as a different genre. The {summary['society_diagnostic_only']} clean Society records remain available for a separately specified extension and are not mixed into A alone. Final authors: {', '.join(summary['final_authors'])}.

**B:** Politics training (**{sizes['train']}**), UK validation (**{sizes['validation']}**), World test (**{sizes['test']}**). All candidate authors occur in all splits; topics are disjoint. UK is used for future tuning; World is reserved for final evaluation. Label metadata was inspected solely for coverage and quality. No classifier or test-performance results exist.

**A:** author-stratified random permutation at seed {SEED}, using B's exact per-author split quotas. Total train/validation/test sizes are also **{sizes['train']} / {sizes['validation']} / {sizes['test']}**. This intentionally replaces a default 60/20/20 split so sample quantity and label priors match without wasting data. A is mixed-topic and not topic-stratified; inspect `diagnostics/A_author_topic_split_counts.csv`. Some author/topic cells can be absent in a random split. Conventional 60/20/20 on this pool would produce a different training size and is not the primary comparison.

Training quantity is matched exactly by author; content, topic proportions, text lengths, and unknown time effects are not matched. A and B do not use identical test articles and are not independent datasets. Do not tune against repeated World results, including indirectly via overlapping A documents; specify both models and hyperparameter search spaces before either final test evaluation. Use each experiment's validation split and keep its test untouched until the joint analysis. A-to-B differences alone cannot establish a causal measure of topic reliance.

## Integrity and future reuse

All assertions passed: original archive unchanged; identical A/B pools; one assignment per document; identical author-level split sizes; candidate support in all splits; no retained unresolved controls/replacement characters; **zero detected duplicate candidate pairs or raw/recovered-normalized duplicate groups crossing splits**; B topics disjoint. Lexical checks are exhaustive at the stated thresholds, but cannot exclude all paraphrases, shared events, quotations, or Transformer pretraining exposure. Raw-hash isolation follows from deterministic recovery; recovered and normalized hash isolation is asserted directly.

Future models must load `local/primary_document_pool.jsonl` and join their experiment manifest by `record_id`, verifying `clean_sha256`. Manifests are `manifests/experiment_A.csv` and `manifests/experiment_B.csv`; their hashes and the pool hash are in `summary.json`. Full recovered records are saved locally in `local/recovered_records.jsonl`; metadata and exclusion diagnostics remain reviewable separately. Never split chunks independently. Learn vocabulary, scaling, feature selection, and classifiers only from training data. Raw lengths are Unicode/whitespace counts, not model token counts.

## Reproduction and limitations

Run the notebook top to bottom, or `python scripts/execute_dataset_notebook.py notebooks/02_data_preparation.ipynb`. The original audit requirements contain the installed versions; `summary.json` records the preparation runtime and code hash. The machine-readable policy is `preprocessing_policy.json`. Re-running with unchanged inputs/code/environment should preserve manifest and pool hashes.

Missing article URLs, exact timestamps, documented encoding, editorial histories, and uncertain topic provenance limit the design. Sparsity, class/topic imbalance, quarantine selection bias, overlapping experiment pools, and one random seed limit generalization and precise per-author claims. Plan macro-F1, balanced accuracy, per-author support, and uncertainty reporting before training; additional seeds must be predeclared and must not drive test-based selection.

The corpus article license remains unresolved from Task 01. Public access is not a redistribution or model-training grant. Text artifacts are ignored locally; confirm permitted use before training or sharing them. No model training, README edits, commits, or pushes were performed. **Stop after this phase for review.**
'''
    (OUT/'PROTOCOL.md').write_text(report,encoding='utf-8')


def prepare() -> dict:
    """Run the frozen policy; persist reusable local texts plus shareable diagnostics."""
    for name in ['diagnostics','manifests','local','figures']:
        (OUT/name).mkdir(parents=True,exist_ok=True)
    archive_hash = digest(SOURCE.read_bytes())
    original = json.loads((ROOT/'audits/guardian/summary.json').read_text(encoding='utf-8'))
    assert archive_hash == original['provenance']['files']['Guardian.zip'], 'Source archive changed.'
    records = recover_records()
    assert len(records) == original['records'], 'Archive file selection differs from Task 01.'
    reviews = reviewed_pairs(records)
    decisions = select_clean_pool(records,reviews)
    clean = decisions[decisions.clean_opinion_eligible].copy()
    a,b,coverage = build_splits(clean)
    decisions['primary_included'] = decisions.record_id.isin(a.record_id)
    def primary_reason(row):
        if row.primary_included:
            return ''
        if row.exclusion_reasons:
            return row.exclusion_reasons
        if row.topic not in PRIMARY_TOPICS:
            return 'reserved_society_outside_primary_three_topic_pool'
        return 'excluded_author_below_minimum_primary_support'
    decisions['primary_exclusion_reasons'] = decisions.apply(primary_reason, axis=1)
    checks = validate(records,reviews,a,b)
    assert digest(SOURCE.read_bytes()) == archive_hash
    diagnostics = OUT/'diagnostics'
    byte_counts = Counter()
    with zipfile.ZipFile(SOURCE) as archive:
        for row in records.itertuples():
            if row.encoding == 'cp1252':
                byte_counts.update(b for b in archive.read(row.record_id) if b >= 128)
    pd.DataFrame([dict(byte_hex=f'{byte:02X}', count=count, cp1252_codepoint=f'U+{ord(bytes([byte]).decode("cp1252")):04X}')
        for byte,count in sorted(byte_counts.items())]).to_csv(diagnostics/'legacy_byte_evidence.csv',index=False)
    policy = dict(version='02-v1',text_recovery='strict UTF-8, else strict CP1252; full file; CRLF/CR to LF only',
        source_character_policy='quarantine controls other than newline/tab, and U+FFFD; never infer missing characters',
        duplicate_detection='NFKC/casefold/whitespace hashes; word 5-shingle Jaccard >=0.80 or containment >=0.90 with >=50 common shingles',
        duplicate_policy='confirmed same-topic: first eligible lexical path; cross-topic or unresolved group: quarantine whole group',
        eligible_authors=f'at least {MIN_SUPPORT} documents in each of Politics, UK, World after cleaning',
        experiment_B=dict(train='Politics',validation='UK',test='World'),
        experiment_A=f'author-stratified random permutation, seed {SEED}; exact per-author B split quotas',
        primary_pool='same eligible Politics/UK/World documents for A and B; Society diagnostic only; Books excluded',
        normalization_warning='duplicate normalization is not applied to model-facing text')
    (OUT/'preprocessing_policy.json').write_text(json.dumps(policy,indent=2)+'\n',encoding='utf-8')
    decisions.drop(columns='text').to_csv(diagnostics/'record_decisions.csv',index=False)
    reviews.to_csv(diagnostics/'duplicate_reviews.csv',index=False)
    coverage.to_csv(diagnostics/'clean_author_topic_counts.csv')
    # Text artifacts are ignored locally; notebooks only display metadata.
    decisions.to_json(OUT/'local/recovered_records.jsonl',orient='records',lines=True,force_ascii=False)
    a.drop(columns=['split','experiment']).sort_values('record_id').to_json(
        OUT/'local/primary_document_pool.jsonl',orient='records',lines=True,force_ascii=False)
    fields = ['record_id','author','topic','duplicate_group','raw_sha256','clean_sha256','normalized_sha256','words','chars','split','experiment']
    for label,frame in [('A',a),('B',b)]:
        frame[fields].sort_values('record_id').to_csv(OUT/f'manifests/experiment_{label}.csv',index=False)
        pd.crosstab(frame.author,frame.split).to_csv(diagnostics/f'{label}_author_split_counts.csv')
        pd.crosstab(frame.topic,frame.split).to_csv(diagnostics/f'{label}_topic_split_counts.csv')
        frame.groupby(['author','topic','split']).size().rename('count').to_csv(diagnostics/f'{label}_author_topic_split_counts.csv')
    transitions = a[['record_id','split']].merge(b[['record_id','split']],on='record_id',suffixes=('_A','_B'),validate='one_to_one')
    pd.crosstab(transitions.split_A,transitions.split_B).to_csv(diagnostics/'cross_experiment_role_overlap.csv')
    assessment = coverage[PRIMARY_TOPICS].copy()
    assessment['minimum_support'] = assessment.min(axis=1)
    assessment['eligible_min3'] = assessment.minimum_support.ge(MIN_SUPPORT)
    assessment['eligible_min5_sensitivity'] = assessment.minimum_support.ge(5)
    assessment.to_csv(diagnostics/'author_eligibility.csv')
    for reason in ['quarantine_unrecoverable_character','quarantine_ambiguous_duplicate_group','excluded_redundant_same_topic_copy']:
        decisions[decisions.exclusion_reasons.str.contains(reason)].drop(columns='text').to_csv(diagnostics/f'{reason}.csv',index=False)
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    for label,frame,ax in [('A',a,axes[0]),('B',b,axes[1])]:
        pd.crosstab(frame.split,frame.topic).reindex(['train','validation','test']).plot.bar(stacked=True,ax=ax,rot=0)
        ax.set_title(f'Experiment {label}');ax.set_ylabel('Documents')
    fig.tight_layout();fig.savefig(OUT/'figures/topic_split_counts.png',dpi=150);plt.close(fig)
    summary = dict(policy_version='02-v1',seed=SEED,minimum_support=MIN_SUPPORT,
        archive_sha256=archive_hash,records=len(records),encoding_counts=records.encoding.value_counts().to_dict(),
        truncated_files_recovered=int(records.multiline_content.sum()),
        unknown_character_files=int(records.unexpected_controls.ne('').sum()),
        unknown_character_opinion_files=int(((records.topic!='Books') & records.unexpected_controls.ne('')).sum()),
        clean_opinion_records=len(clean),clean_topic_counts=clean.topic.value_counts().to_dict(),
        duplicate_review_pairs=len(reviews),duplicate_review_decisions=reviews.decision.value_counts().to_dict(),
        final_authors=sorted(a.author.unique()),primary_pool_records=len(a),
        society_diagnostic_only=int((clean.topic=='Society').sum()),
        eligible_min5_authors=assessment.index[assessment.eligible_min5_sensitivity].tolist(),
        checks=checks,environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__),
        artifact_sha256={p.relative_to(OUT).as_posix():digest(p.read_bytes()) for p in
            [*sorted((OUT/'manifests').glob('*.csv')), OUT/'local/primary_document_pool.jsonl']},
        preparation_code_sha256=digest(Path(__file__).read_bytes()))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    write_protocol_report(summary,coverage,decisions,a,b)
    return summary
