"""Portable corrected Guardian replay. Default is read-only verification, never training.

No Git executable, .git directory or historical private workspace is required.
All expensive stages require --execute-training and an isolated --workspace.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REVISION = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
ORIGINAL = '5b482ae667ccb6342a11311cd53419633ced86c33c3e5b3987e9a49d55ac7b3d'
CORRECTED = '0f8e94436526727777dd6b165db8b111f15eb51f9a9aed012b95e1cc7ecb6c41'
EXCLUDED = {'.git', '.venv', '.venv_reuters', '.venv_transformer', '__pycache__',
            'local', 'cache', 'models', '.pytest_cache', '.codex', '.idea', '.vscode'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def run(script, *args, cwd=None, env=None):
    subprocess.run([sys.executable, '-B', str(script), *map(str, args)],
                   cwd=cwd or ROOT, env=env, check=True)


def copy_public(destination):
    # Filesystem copy also works in extracted submissions with no Git metadata.
    shutil.copytree(ROOT, destination,
                    ignore=lambda directory, names: [n for n in names if n in EXCLUDED])


def setup(workspace, assets):
    workspace = workspace.resolve()
    if workspace.exists() or workspace == ROOT or workspace in ROOT.parents:
        raise FileExistsError('Choose a fresh isolated workspace; nothing is overwritten.')
    # Avoid recursion when the requested output lies below the source tree.
    if workspace.is_relative_to(ROOT):
        raise ValueError('Use a workspace outside this publication folder.')
    reference = workspace / 'reference'
    workspace.mkdir(parents=True)
    copy_public(reference)
    if assets:
        assets = assets.resolve()
        # Only runtime inputs are copied; never overlay source or saved results.
        for relative in ['data/guardian_prepared/local', 'data/reuters_prepared/local',
                         f'models/transformer_embeddings/{REVISION}',
                         'results/transformer_embeddings/cache',
                         'results/reuters_baselines/minilm/cache',
                         'results/scientific_analysis_phase3/local/nltk_data']:
            source = assets / relative
            if source.is_dir():
                shutil.copytree(source, reference / relative, dirs_exist_ok=True)
    save(workspace / 'replay.json', dict(version=1, source='public filesystem copy',
         private_git_metadata_required=False, training_executed=False,
         stages=['inputs', 'classical', 'neural', 'science', 'finalize'],
         corrected_pool_sha256=CORRECTED, model_revision=REVISION))
    print('Isolated public reference created. Run inputs with authorized assets next.')


def require_inputs(reference):
    pool = reference / 'data/guardian_prepared/local/primary_document_pool.jsonl'
    if not pool.is_file():
        raise FileNotFoundError('Authorized original Guardian pool absent. See docs/REPRODUCTION.md.')
    if digest(pool) != ORIGINAL:
        raise ValueError('Original pool differs from the frozen benchmark.')
    status = json.loads((reference / 'results/transformer_embeddings/run_status.json').read_text())
    model = reference / 'models/transformer_embeddings' / REVISION
    for name, expected in status['model_artifact_sha256'].items():
        if not (model / name).is_file() or digest(model / name) != expected:
            raise ValueError(f'Missing or incorrect pinned encoder artifact: {name}')


def original_embeddings(reference):
    # Inference only. Recreate an omitted cache using the published extractor.
    sys.path.insert(0, str(reference))
    import numpy as np
    import pandas as pd
    import torch
    from transformers import AutoTokenizer, AutoModel
    from src.transformer_embeddings import cached_document_embedding
    from src.minilm_experiments import verified_guardian_embeddings
    pool = pd.read_json(reference / 'data/guardian_prepared/local/primary_document_pool.jsonl', lines=True)
    cache = reference / 'results/transformer_embeddings/cache'
    if (cache / 'document_embeddings.npz').is_file():
        verified_guardian_embeddings(reference, pool)
        return
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    directory = reference / 'models/transformer_embeddings' / REVISION
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    model = AutoModel.from_pretrained(directory, local_files_only=True, use_safetensors=True)
    model.requires_grad_(False)
    model.eval()
    config = json.loads((reference / 'results/transformer_embeddings/model_configuration.json').read_text())
    vectors = [cached_document_embedding(row.record_id, row.text, row.clean_sha256,
               config, cache / 'articles', tokenizer, model, batch_size=16)[0]
               for row in pool.itertuples()]
    matrix = np.stack(vectors)
    status_path = reference / 'results/transformer_embeddings/run_status.json'
    status = json.loads(status_path.read_text())
    if hashlib.sha256(matrix.tobytes()).hexdigest() != status['embedding_matrix_sha256']:
        raise ValueError('Regenerated original vectors differ; stop rather than silently changing the benchmark.')
    np.savez_compressed(cache / 'document_embeddings.npz', record_ids=pool.record_id.to_numpy(),
                        embeddings=matrix, configuration=np.array(json.dumps(config, sort_keys=True)))
    verified_guardian_embeddings(reference, pool)


def remove_scratch(path, workspace):
    path = path.resolve()
    workspace = workspace.resolve()
    if path == workspace or not path.is_relative_to(workspace):
        raise ValueError('Refuse removal outside the designated scratch workspace.')
    shutil.rmtree(path)


def inputs(workspace):
    reference = workspace / 'reference'
    working = workspace / 'corrected'
    if working.exists():
        raise FileExistsError('Corrected workspace already exists; preserve it.')
    require_inputs(reference)
    original_embeddings(reference)
    run(ROOT / 'verification/guardian_correction/scripts/build_candidate.py',
        '--root', reference, '--output', workspace / 'corrected_data')
    if digest(workspace / 'corrected_data/local/primary_document_pool.jsonl') != CORRECTED:
        raise ValueError('Corrected pool hash differs from the approved release.')
    shutil.copytree(reference, working)
    # Alias only inside scratch: historical loaders retain their original behavior.
    target = working / 'data/guardian_prepared'
    remove_scratch(target, working)
    shutil.copytree(workspace / 'corrected_data', target)
    for relative in ['results/guardian_correction', 'results/guardian_neural',
                     'results/minilm_finetuning/guardian', 'results/scientific_analysis_corrected']:
        target = working / relative
        if target.exists():
            remove_scratch(target, working)
    # Exact, recorded scratch-only routing transformation; algorithms are unchanged.
    patches = {}
    for source in (working / 'src').glob('phase3_*.py'):
        before = source.read_text(encoding='utf-8')
        after = before.replace("ROOT/'results/scientific_analysis_phase3'", "ROOT/'results/scientific_analysis_corrected'")
        if after != before:
            patches[source.relative_to(working).as_posix()] = {'before': digest(source)}
            source.write_text(after, encoding='utf-8')
            patches[source.relative_to(working).as_posix()]['after'] = digest(source)
    science = working / 'results/scientific_analysis_corrected'
    science.mkdir(parents=True)
    shutil.copy2(reference / 'results/scientific_analysis_phase3/protocol_freeze.json', science)
    resources = reference / 'results/scientific_analysis_phase3/local/nltk_data'
    if resources.is_dir():
        shutil.copytree(resources, science / 'local/nltk_data')
    save(workspace / 'routing.json', dict(scratch_source_changes=patches,
         data_alias='corrected_data -> corrected/data/guardian_prepared',
         public_results_overwritten=False))
    env = environment(workspace)
    run(ROOT / 'verification/guardian_correction/scripts/execute_correction.py', '--prepare-only', env=env)
    print('Corrected inputs and caches prepared. No model fitted.')


def environment(workspace):
    return dict(os.environ, NLP_CORRECTION_WORKSPACE=str(workspace / 'corrected'),
                NLP_REFERENCE_ROOT=str(workspace / 'reference'),
                NLP_CORRECTED_RELEASE=str(workspace / 'release'), MPLBACKEND='Agg')


def verify():
    # Quick numerical verification needs no article bodies, encoder, checkpoints or Git.
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import pandas as pd
    from sklearn.metrics import confusion_matrix
    from src.classification import classification_metrics
    from src.current_benchmark import current_predictions
    checks = []
    for protocol in ['guardian_A', 'guardian_B', 'reuters']:
        for method in ['tfidf', 'stylometry', 'minilm', 'frozen', 'partial', 'full']:
            neural = method in ['frozen', 'partial', 'full']
            pred = current_predictions(ROOT, protocol, method, neural=neural)
            labels = sorted(pred.true_label.unique())
            metrics = classification_metrics(pred.true_label, pred.predicted_label, labels)
            if protocol.startswith('guardian'):
                base = ROOT / 'results/guardian_authorid_v1'
                directory = base / (f'neural/guardian/{protocol[-1]}/{method}/seed_42/test_evaluation'
                                   if neural else f'main/{protocol}/{method}')
                expected = json.loads((directory / 'metrics.json').read_text())
                for key in metrics:
                    if key in expected:
                        np.testing.assert_allclose(metrics[key], expected[key], atol=1e-14)
                filename = f'confusion_matrix_{protocol}.csv' if neural else 'confusion_matrix.csv'
                np.testing.assert_array_equal(pd.read_csv(directory / filename, index_col=0),
                    confusion_matrix(pred.true_label, pred.predicted_label, labels=labels))
            checks.append(dict(protocol=protocol, method=method, n=len(pred), **metrics))
    print(json.dumps(dict(status='passed', predictions_checked=checks), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['verify', 'setup', 'inputs', 'classical', 'neural', 'science', 'finalize'], default='verify')
    parser.add_argument('--workspace', type=Path)
    parser.add_argument('--assets', type=Path, help='Optional authorized runtime-input directory; source code is never copied from here.')
    parser.add_argument('--execute-training', action='store_true')
    args = parser.parse_args()
    if args.stage == 'verify':
        verify()
        return
    if args.workspace is None:
        parser.error('--workspace is required outside the publication folder.')
    workspace = args.workspace.resolve()
    if args.stage == 'setup':
        setup(workspace, args.assets)
        return
    if not (workspace / 'replay.json').is_file():
        parser.error('Run setup first.')
    if args.stage == 'inputs':
        inputs(workspace)
        return
    if not args.execute_training:
        parser.error('Expensive replay stages require explicit --execute-training; no action performed.')
    env = environment(workspace)
    scripts = ROOT / 'verification/guardian_correction/scripts'
    if args.stage == 'classical':
        run(scripts / 'execute_correction.py', '--classical-only', '--execute-training', env=env)
    elif args.stage == 'neural':
        run(workspace / 'corrected/scripts/run_guardian_neural.py', '--execute', cwd=workspace / 'corrected', env=env)
    elif args.stage == 'science':
        # Generate text-only historical variants from authorized inputs, without fitting.
        run(scripts / 'prepare_reference_variants.py', env=env)
        run(scripts / 'refresh_science.py', 'pre', '--execute-training', env=env)
    else:
        run(scripts / 'finalize_results.py', '--execute-training', env=env)


if __name__ == '__main__':
    main()
