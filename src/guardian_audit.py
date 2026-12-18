"""Audit Guardian without executing remote code or training classifiers.

Run: python scripts/audit_guardian.py [--download] [--revision COMMIT]
The archive remains local; outputs contain metadata, never article bodies.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import platform
import re
import sys
import unicodedata
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'audits' / 'guardian'
REVISION = 'c597cae2314ea05de6792a5a7d5f1185f639d2a0'
TOPICS = ['Politics', 'Society', 'UK', 'World', 'Books']


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(url: str, path: Path) -> None:
    """Use public URLs only; HTTP failures propagate, with no access bypass."""
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    path.write_bytes(response.content)


def inspect_loader(path: Path) -> tuple[str, list[dict]]:
    """Parse literals with AST; never import or execute the remote loader."""
    tree = ast.parse(path.read_text(encoding='utf-8'))
    url = next(ast.literal_eval(n.value) for n in tree.body
               if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '_URL' for t in n.targets))
    configs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'GuardianAuthorshipConfig':
            kw = {k.arg: k.value for k in node.keywords}
            # Configuration names in this revision are f-strings with integer literals.
            name = ''.join(v.value if isinstance(v, ast.Constant) else str(ast.literal_eval(v.value))
                           for v in kw['name'].values)
            configs.append(dict(name=name, **{s: ast.literal_eval(kw[k]).split(',') for s, k in
                [('train', 'train_folder'), ('validation', 'valid_folder'), ('test', 'test_folder')]}))
    return url, configs


def read_archive(path: Path) -> tuple[pd.DataFrame, list[dict]]:
    rows, inventory = [], []
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            info = archive.getinfo(name)
            inventory.append(dict(path=name, bytes=info.file_size, directory=info.is_dir()))
            parts = name.split('/')
            if info.is_dir() or 'Guardian_original' not in parts:
                continue
            tail = parts[parts.index('Guardian_original') + 1:]
            if len(tail) != 3 or tail[0] not in TOPICS:
                continue
            raw = archive.read(name)
            try:
                full = raw.decode('utf-8')
                bad = False
            except UnicodeDecodeError:
                full, bad = raw.decode('utf-8', errors='ignore'), True
            # Match text-mode universal newlines and first-line behavior of HF loader.
            full = full.replace('\r\n', '\n').replace('\r', '\n')
            lines = full.splitlines(keepends=True)
            text = lines[0] if lines else ''
            normalized = ' '.join(unicodedata.normalize('NFKC', text).casefold().split())
            rows.append(dict(record_id=name, topic=tail[0], author=tail[1],
                genre='book review' if tail[0] == 'Books' else 'opinion article',
                text=text, full_text=full, raw_sha256=sha(raw), text_sha256=sha(text.encode()),
                normalized_sha256=sha(normalized.encode()), words=len(text.split()), chars=len(text),
                full_words=len(full.split()), full_chars=len(full), lines=len(lines),
                invalid_utf8=bad, empty=not text.strip(), discarded_nonwhitespace=bool(full[len(text):].strip())))
    return pd.DataFrame(rows), inventory


def shingle_pairs(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Exhaustive casefolded Unicode word 5-shingle Jaccard and containment.

    Flags Jaccard >= threshold OR containment >= .90 with >=50 common shingles.
    This detects lexical reuse, not paraphrases; candidates require human review.
    """
    shingles = []
    for text in df.text:
        tokens = re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold())
        shingles.append(set(zip(*(tokens[i:] for i in range(5)))))
    pairs = []
    for i, j in itertools.combinations(range(len(df)), 2):
        a, b = shingles[i], shingles[j]
        common = len(a & b)
        jac = common / len(a | b) if a or b else 0
        containment = common / min(len(a), len(b)) if a and b else 0
        if jac >= threshold or (containment >= .90 and common >= 50):
            pairs.append(dict(left=df.iloc[i].record_id, right=df.iloc[j].record_id,
                              jaccard=jac, containment=containment, common_shingles=common,
                              same_author=df.iloc[i].author == df.iloc[j].author,
                              same_topic=df.iloc[i].topic == df.iloc[j].topic))
    return pd.DataFrame(pairs, columns=['left', 'right', 'jaccard', 'containment', 'common_shingles', 'same_author', 'same_topic'])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--revision', default=REVISION)
    parser.add_argument('--near-threshold', type=float, default=.80)
    args = parser.parse_args(argv)
    for folder in ['source', 'tables', 'figures']:
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    source, tables = OUT / 'source', OUT / 'tables'
    if args.download:
        base = f'https://huggingface.co/datasets/Efstathios/guardian_authorship/resolve/{args.revision}'
        for name in ['README.md', 'guardian_authorship.py']:
            fetch(f'{base}/{name}', source / name)
    url, configs = inspect_loader(source / 'guardian_authorship.py')
    if args.download:
        fetch(url, source / 'Guardian.zip')
    df, inventory = read_archive(source / 'Guardian.zip')
    if df.empty:
        raise ValueError('No original corpus records found; inspect archive layout.')
    pd.DataFrame(inventory).to_csv(tables / 'archive_inventory.csv', index=False)
    counts = pd.crosstab(df.author, df.topic).reindex(columns=TOPICS, fill_value=0)
    counts.to_csv(tables / 'author_topic_counts.csv')
    counts.stack().rename('count').reset_index().query('count < 5').to_csv(tables / 'underrepresented_cells.csv', index=False)
    meta = df.drop(columns=['text', 'full_text'])
    meta.to_csv(tables / 'records.csv', index=False)
    for group in ['topic', 'author', 'genre']:
        df.groupby(group)[['words', 'chars']].describe(percentiles=[.05, .25, .5, .75, .95]).to_csv(tables / f'lengths_by_{group}.csv')
    lengths = df[['words', 'chars', 'full_words', 'full_chars']].describe(percentiles=[.05, .25, .5, .75, .95])
    lengths.to_csv(tables / 'lengths_overall.csv')
    duplicates = {}
    for field in ['raw_sha256', 'text_sha256', 'normalized_sha256']:
        selected = meta[meta.duplicated(field, keep=False)]
        selected.to_csv(tables / f'duplicates_{field}.csv', index=False)
        duplicates[field] = dict(records=len(selected), groups=int(selected[field].nunique()))
    pairs = shingle_pairs(df, args.near_threshold)
    pairs.to_csv(tables / 'near_duplicates.csv', index=False)
    full_view = df.copy()
    full_view['text'] = full_view.full_text
    full_pairs = shingle_pairs(full_view, args.near_threshold)
    full_pairs.to_csv(tables / 'near_duplicates_full_text.csv', index=False)
    risky = set(zip(pairs.left, pairs.right))
    risky.update(zip(full_pairs.left, full_pairs.right))
    for _, group in meta.groupby('normalized_sha256'):
        risky.update(itertools.combinations(sorted(group.record_id), 2))
    split_rows, assignments = [], []
    for config in configs:
        mapping = {}
        author_sets = []
        for split in ['train', 'validation', 'test']:
            subset = df[df.topic.isin(config[split])]
            author_sets.append(set(subset.author))
            mapping.update(dict.fromkeys(subset.record_id, split))
            for author in sorted(df.author.unique()):
                split_rows.append(dict(config=config['name'], split=split, topics=','.join(config[split]),
                                       author=author, count=int((subset.author == author).sum())))
            assignments.extend(dict(config=config['name'], split=split, record_id=r) for r in subset.record_id)
        config['same_candidate_authors'] = all(s == author_sets[0] for s in author_sets)
        config['cross_split_flagged_pairs'] = sum(a in mapping and b in mapping and mapping[a] != mapping[b] for a,b in risky)
        config['sizes'] = {s: sum(v == s for v in mapping.values()) for s in ['train', 'validation', 'test']}
    pd.DataFrame(split_rows).to_csv(tables / 'provided_split_author_counts.csv', index=False)
    pd.DataFrame(assignments).to_csv(tables / 'provided_split_manifest.csv', index=False)
    # Construct a provisional author-stratified standard split over opinion
    # articles. Union duplicate candidates first, including across topic labels.
    parent = {r: r for r in df.record_id}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a,b in risky:
        parent[find(b)] = find(a)
    standard = df[df.topic != 'Books'].copy()
    standard['group'] = standard.record_id.map(find)
    rng = np.random.default_rng(42)
    manifest, blocked = [], []
    for group_id, group in standard.groupby('group'):
        if group.author.nunique() > 1:
            blocked.append(group_id)
    if not blocked:
        for author, cell in standard.groupby('author'):
            groups = sorted(cell.group.unique())
            rng.shuffle(groups)
            n = len(groups)
            ntest = max(1, round(.2*n)) if n >= 3 else 0
            nval = max(1, round(.2*n)) if n >= 3 else 0
            for k,g in enumerate(groups):
                split = 'test' if k < ntest else 'validation' if k < ntest+nval else 'train'
                manifest.extend(dict(record_id=row.record_id, group=g, author=author, topic=row.topic, split=split)
                                for row in cell[cell.group == g].itertuples())
    pd.DataFrame(manifest).to_csv(tables / 'standard_split_provisional.csv', index=False)
    if manifest:
        pd.crosstab(pd.DataFrame(manifest).author, pd.DataFrame(manifest).split).to_csv(tables / 'standard_split_author_counts.csv')
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(counts.values, cmap='Blues')
    ax.set_xticks(range(5), TOPICS); ax.set_yticks(range(len(counts)), counts.index)
    for i,j in itertools.product(range(len(counts)), range(5)):
        ax.text(j,i,str(counts.iloc[i,j]),ha='center',va='center')
    fig.colorbar(im, ax=ax); fig.tight_layout(); fig.savefig(OUT/'figures/author_topic_counts.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    for ax, field in zip(axes, ['words', 'chars']):
        ax.hist(df[field], bins=30, edgecolor='white'); ax.set_xlabel(field); ax.set_ylabel('Articles')
    fig.tight_layout(); fig.savefig(OUT/'figures/length_distributions.png',dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4))
    ax.boxplot([df.loc[df.topic==t,'words'] for t in TOPICS], tick_labels=TOPICS)
    ax.set_ylabel('Whitespace-delimited words'); fig.tight_layout(); fig.savefig(OUT/'figures/words_by_topic.png',dpi=160); plt.close(fig)
    summary = dict(records=len(df), authors=df.author.nunique(), topics=df.topic.nunique(), genres=df.genre.value_counts().to_dict(),
        topic_counts=df.topic.value_counts().to_dict(), empty=int(df['empty'].sum()),
        invalid_utf8=int(df.invalid_utf8.sum()), multiline=int((df.lines>1).sum()),
        truncated_nonwhitespace=int(df.discarded_nonwhitespace.sum()), duplicates=duplicates,
        near_duplicate_pairs=len(pairs), full_text_near_duplicate_pairs=len(full_pairs), near_threshold=args.near_threshold,
        missing_cells=int((counts==0).sum().sum()), cells_below_5=int((counts<5).sum().sum()),
        configurations=configs, standard_split_blocked_groups=blocked,
        standard_split_sizes=pd.DataFrame(manifest).split.value_counts().to_dict() if manifest else {},
        length_statistics=json.loads(lengths.to_json()),
        provenance=dict(revision=args.revision, archive_url=url, files={p.name:sha(p.read_bytes()) for p in source.iterdir() if p.is_file()},
                        executed_utc=datetime.now(timezone.utc).isoformat()),
        environment=dict(python=sys.version, platform=platform.platform(), numpy=np.__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__, requests=requests.__version__))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['configurations','length_statistics','provenance','environment']},indent=2))


if __name__ == '__main__':
    main()
