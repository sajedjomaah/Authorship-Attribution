"""Read-only scientific regression checks; classifier fits use synthetic data only."""
import ast
import hashlib
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest

import numpy as np
import pandas as pd
import warnings
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             precision_recall_fscore_support)
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.classification import (classification_metrics, export_evaluation,
                                rank_candidates, select_scaled_logistic_regression)
from src.experiment_data import (attach_texts, load_prepared_files,
                                 validate_experiments, verify_input_hashes)
from src.stylometric_features import extract_features, feature_descriptions

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = json.loads((ROOT / "tests/reference_artifacts.json").read_text(encoding="utf-8"))
PUBLICATION = json.loads((ROOT / "PUBLICATION_VIEW.json").read_text(encoding="utf-8"))
METHODS = ["tfidf_baseline", "stylometric", "transformer_embeddings", "mpnet_embeddings"]


class UnitTests(unittest.TestCase):
    def test_selection_matches_original_synthetic_runs(self):
        rng = np.random.default_rng(42)
        labels = [f"author_{i:02}" for i in range(13)]
        train = pd.DataFrame(rng.normal(size=(97, 6)))
        validation = pd.DataFrame(rng.normal(size=(78, 6)))
        data = {"train": (train, pd.Series([labels[i % 13] for i in range(97)])),
                "validation": (validation, pd.Series([labels[i % 13] for i in range(78)]))}
        config = dict(solver="lbfgs", max_iter=2000, random_state=42, tol=1e-4)
        for mode, tie in [("classical", True), ("encoder", False)]:
            with self.subTest(mode=mode):
                expected = REFERENCE[mode + "_synthetic_reference"]
                run = select_scaled_logistic_regression(data, [.1, 1., 10.], config, labels, tie)
                pd.testing.assert_frame_equal(run["validation"].reset_index(drop=True),
                                              pd.DataFrame(expected["validation"]), atol=1e-12)
                self.assertEqual(run["selected_C"], expected["selected_C"])
                self.assertEqual(run["pipeline"].predict(validation).tolist(), expected["predictions"])
                scaler = run["pipeline"].named_steps["scaler"]
                np.testing.assert_allclose(scaler.mean_, train.mean())
                np.testing.assert_allclose(scaler.var_, train.var(ddof=0))
                self.assertEqual(scaler.n_samples_seen_, 97)

    def test_tfidf_and_ablation_wrappers_match_original(self):
        rng = np.random.default_rng(42)
        labels = [f"author_{i:02}" for i in range(13)]
        train, validation = pd.DataFrame(rng.normal(size=(97, 6))), pd.DataFrame(rng.normal(size=(78, 6)))
        yt = pd.Series([labels[i % 13] for i in range(97)])
        yv = pd.Series([labels[i % 13] for i in range(78)])
        namespace = dict(globals(), labels=labels, C_VALUES=[.1, 1., 10.],
                         LR_CONFIG=dict(solver="lbfgs", max_iter=2000, random_state=42, tol=1e-4))
        for name, index, function in [("06_scientific_analysis.ipynb", 7, "ablate"),
                                      ("03_tfidf_baseline.ipynb", 14, "fit_and_select")]:
            notebook = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
            source = "".join(notebook["cells"][index]["source"])
            node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == function)
            exec(ast.get_source_segment(source, node), namespace)
            if function == "ablate":
                scores, prediction = namespace[function](train, yt, validation, yv, [0, 2, 5])
                expected = REFERENCE["ablation_synthetic_reference"]
            else:
                namespace["TFIDF_CONFIG"] = dict(ngram_range=(1, 1), lowercase=True, stop_words=None,
                    min_df=2, max_df=1., sublinear_tf=True, use_idf=True, smooth_idf=True, norm="l2")
                def texts(ys):
                    return pd.Series([f"common news words authorword{y[-2:]} token{i % 5} repeated common"
                                      for i, y in enumerate(ys)])
                data = {"train": (texts(yt), yt), "validation": (texts(yv), yv),
                        "test": (texts(yv.iloc[:13]), yv.iloc[:13])}
                run = namespace[function](data)
                scores = run["validation"]
                prediction = run["classifier"].predict(run["matrices"]["validation"])
                expected = REFERENCE["tfidf_synthetic_reference"]
                self.assertEqual(run["selected_C"], expected["selected_C"])
                self.assertEqual(run["vectorizer"].vocabulary_, expected["vocabulary"])
            pd.testing.assert_frame_equal(scores.reset_index(drop=True), pd.DataFrame(expected["validation"]), atol=1e-12)
            self.assertEqual(prediction.tolist(), expected["predictions"])

    def test_scientific_configuration_assignments_unchanged(self):
        for name, expected in REFERENCE["scientific_assignments"].items():
            notebook = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
            actual = {}
            for cell in notebook["cells"]:
                if cell["cell_type"] != "code":
                    continue
                for node in ast.parse("".join(cell["source"])).body:
                    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                        if node.targets[0].id in expected:
                            actual[node.targets[0].id] = ast.dump(node.value)
            self.assertEqual(actual, expected, name)

    def test_tie_breaks_are_phase_specific_and_stable(self):
        rows = [{"C": 10., "macro_f1": .5, "accuracy": .8},
                {"C": .1, "macro_f1": .5, "accuracy": .7},
                {"C": 1., "macro_f1": .5, "accuracy": .8}]
        self.assertEqual(rank_candidates(rows, True).iloc[0].C, 1.)
        self.assertEqual(rank_candidates(rows, False).iloc[0].C, .1)

    def test_attach_texts_preserves_order_and_rejects_bad_inputs(self):
        texts = ["First article.", "Second article."]
        pool = pd.DataFrame({"record_id": ["a", "b"], "text": texts,
                             "clean_sha256": [hashlib.sha256(t.encode()).hexdigest() for t in texts]})
        manifest = pool[["record_id", "clean_sha256"]].iloc[::-1].reset_index(drop=True)
        manifest["author"] = ["author_b", "author_a"]
        manifest["split"] = ["train", "test"]
        joined = attach_texts(manifest, pool, "synthetic")
        pd.testing.assert_frame_equal(joined[manifest.columns], manifest)
        self.assertEqual(joined.text.tolist(), texts[::-1])
        for bad_pool in [pool.iloc[:1], pool.assign(text=""), pool.assign(text="changed")]:
            with self.assertRaises(ValueError):
                attach_texts(manifest, bad_pool, "synthetic")
        with self.assertRaises(pd.errors.MergeError):
            attach_texts(manifest, pd.concat([pool, pool]), "synthetic")
        with self.assertRaises(FileNotFoundError):
            load_prepared_files(ROOT / "missing-pool.jsonl", {})

    def test_development_generator_requires_explicit_overwrite(self):
        path = ROOT / "notebooks/02_data_preparation.ipynb"
        before = path.read_bytes()
        result = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/build_preparation_notebook.py")],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--overwrite", result.stderr)
        self.assertEqual(path.read_bytes(), before)

    def test_feature_definitions_and_edge_cases(self):
        descriptions = feature_descriptions()
        self.assertEqual(len(descriptions), 93)
        result = extract_features("I am. I am!")
        self.assertEqual(list(result), descriptions.feature.tolist())
        self.assertEqual(result["sentence_words_mean"], 2)
        self.assertEqual(result["word_chars_mean"], 1.5)
        self.assertEqual(result["type_token_ratio"], .5)
        self.assertTrue(all(value == 0 for value in extract_features("").values()))
        self.assertTrue(np.isfinite(list(extract_features("?! 123").values())).all())
        self.assertEqual(extract_features("It\u2019s fine.")["contracted_word_ratio"], .5)
        with self.assertRaises(TypeError):
            extract_features(None)

    def test_refactored_notebooks_preserve_outputs_and_parse(self):
        for name, expected in REFERENCE["notebook_outputs"].items():
            expected = PUBLICATION["notebook_output_sha256"].get(name, expected)
            notebook = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
            values = [{"outputs": c.get("outputs"), "execution_count": c.get("execution_count")}
                      for c in notebook["cells"]]
            self.assertEqual(hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest(), expected)
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    ast.parse("".join(cell["source"]))


class SavedArtifactTests(unittest.TestCase):
    def test_historical_file_integrity(self):
        missing = []
        for relative, expected in REFERENCE["artifact_sha256"].items():
            path = ROOT / relative
            if not path.is_file():
                missing.append(relative)
                continue
            expected = PUBLICATION["view_artifact_sha256"].get(relative, expected)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected, relative)
        # A clone intentionally omits raw texts, weights and caches; tracked artifacts must still exist.
        scientific_missing = [p for p in missing if p not in PUBLICATION["excluded_historical_artifacts"] and not p.startswith(("models/", "audits/guardian/source/",
            "data/guardian_prepared/local/", "results/transformer_embeddings/cache/", "results/mpnet_embeddings/cache/"))]
        self.assertEqual(scientific_missing, [])
        if missing:
            print(f"Local-only prerequisites absent: {len(missing)} files; present historical files verified.")

    def test_metrics_reports_confusions_and_export_equivalence(self):
        for method in METHODS:
            directory = ROOT / "results" / method
            scores = pd.read_csv(directory / "test_comparison.csv").set_index("Experiment")
            status = json.loads((directory / "run_status.json").read_text())
            for experiment in "AB":
                with self.subTest(method=method, experiment=experiment):
                    manifest = pd.read_csv(ROOT / f"data/guardian_prepared/manifests/experiment_{experiment}.csv")
                    labels = sorted(manifest.author.unique())
                    pred = pd.read_csv(directory / f"test_predictions_{experiment}.csv")
                    expected = manifest.loc[manifest.split.eq("test"), ["record_id", "author"]].reset_index(drop=True)
                    pd.testing.assert_frame_equal(pred[["record_id", "author"]], expected)
                    for key, value in classification_metrics(pred.author, pred.predicted_author, labels).items():
                        self.assertAlmostEqual(value, scores.loc[experiment, key], places=12)
                    validation = rank_candidates(pd.read_csv(directory / f"validation_{experiment}.csv"),
                                                 method not in ["transformer_embeddings", "mpnet_embeddings"])
                    self.assertEqual(validation.iloc[0].C, status["selected_C"][experiment])
                    with tempfile.TemporaryDirectory() as temporary:
                        target = Path(temporary)
                        export_evaluation(pred, pred.predicted_author, labels, target, experiment,
                                          per_author=method != "tfidf_baseline")
                        files = [f"classification_report_{experiment}.csv", f"confusion_matrix_{experiment}.csv",
                                 f"test_predictions_{experiment}.csv"]
                        if method != "tfidf_baseline":
                            files.append(f"per_author_{experiment}.csv")
                        for filename in files:
                            pd.testing.assert_frame_equal(pd.read_csv(target / filename),
                                                          pd.read_csv(directory / filename), atol=1e-12)

    def test_prepared_data_and_all_saved_features(self):
        prepared = ROOT / "data/guardian_prepared"
        pool_path = prepared / "local/primary_document_pool.jsonl"
        if not pool_path.exists():
            self.skipTest("Authorized local article pool is not available.")
        pool, manifests = load_prepared_files(pool_path,
            {e: prepared / f"manifests/experiment_{e}.csv" for e in "AB"})
        experiments = {e: attach_texts(m, pool, e) for e, m in manifests.items()}
        validate_experiments(experiments, sorted(pool.author.unique()))
        self.assertEqual(set(manifests["A"].record_id), set(manifests["B"].record_id))
        pd.testing.assert_frame_equal(pd.crosstab(manifests["A"].author, manifests["A"].split),
                                      pd.crosstab(manifests["B"].author, manifests["B"].split))
        self.assertTrue(manifests["B"].topic.map({"Politics": "train", "UK": "validation", "World": "test"}).equals(manifests["B"].split))
        for frame in manifests.values():
            for column in ["duplicate_group", "raw_sha256", "clean_sha256", "normalized_sha256"]:
                self.assertEqual(frame.groupby(column).split.nunique().max(), 1)
        status = json.loads((ROOT / "results/tfidf_baseline/run_status.json").read_text())
        verify_input_hashes(ROOT, status)
        calculated = pd.DataFrame([extract_features(text) for text in pool.text], index=pool.record_id)
        saved = pd.read_csv(ROOT / "results/stylometric/article_features.csv").set_index("record_id")
        np.testing.assert_allclose(calculated, saved.loc[calculated.index, calculated.columns], atol=1e-12)
        pd.testing.assert_frame_equal(feature_descriptions(), pd.read_csv(ROOT / "results/stylometric/feature_descriptions.csv"))

    def test_saved_stylometric_scalers_and_predictions(self):
        directory = ROOT / "results/stylometric"
        features = pd.read_csv(directory / "article_features.csv").set_index("record_id")
        coefficients = pd.read_csv(directory / "coefficients.csv")
        intercepts = pd.read_csv(directory / "intercepts.csv")
        for experiment in "AB":
            manifest = pd.read_csv(ROOT / f"data/guardian_prepared/manifests/experiment_{experiment}.csv")
            scaler = pd.read_csv(directory / f"scaler_{experiment}.csv").set_index("feature")
            train = features.loc[manifest.loc[manifest.split.eq("train"), "record_id"], scaler.index]
            np.testing.assert_allclose(train.mean(), scaler.training_mean, atol=1e-12)
            np.testing.assert_allclose(train.var(ddof=0), scaler.training_variance, atol=1e-12)
            coef = coefficients.loc[coefficients.Experiment.eq(experiment)].pivot(
                index="Author", columns="Feature", values="Coefficient").loc[:, scaler.index]
            bias = intercepts.loc[intercepts.Experiment.eq(experiment)].set_index("Author").loc[coef.index].Intercept.to_numpy()
            for split in ["validation", "test"]:
                ids = manifest.loc[manifest.split.eq(split), "record_id"]
                values = (features.loc[ids, scaler.index].to_numpy() - scaler.training_mean.to_numpy()) / scaler.training_scale.to_numpy()
                predicted = coef.index.to_numpy()[(values @ coef.to_numpy().T + bias).argmax(axis=1)]
                saved = pd.read_csv(directory / f"{split}_predictions_{experiment}.csv")
                np.testing.assert_array_equal(predicted, saved.predicted_author)

    def test_ablation_validation_only_and_selection(self):
        directory = ROOT / "results/scientific_analysis"
        summary = pd.read_csv(directory / "ablation_validation_summary.csv")
        candidates = pd.read_csv(directory / "ablation_validation_candidates.csv")
        predictions = pd.read_csv(directory / "ablation_validation_predictions.csv")
        groups = pd.read_csv(directory / "feature_groups.csv")
        self.assertEqual(len(groups), 93)
        self.assertTrue(groups.feature.is_unique)
        self.assertEqual(len(summary), 12)
        self.assertEqual(len(candidates), 36)
        for row in summary.itertuples():
            selected = rank_candidates(candidates.loc[candidates.Experiment.eq(row.Experiment) &
                                       candidates.Removed_group.eq(row.Removed_group)]).iloc[0]
            self.assertEqual(selected.C, row.Selected_C)
            pred = predictions.loc[predictions.Experiment.eq(row.Experiment) & predictions.Removed_group.eq(row.Removed_group)]
            manifest = pd.read_csv(ROOT / f"data/guardian_prepared/manifests/experiment_{row.Experiment}.csv")
            pd.testing.assert_frame_equal(pred[["record_id", "author"]].reset_index(drop=True),
                manifest.loc[manifest.split.eq("validation"), ["record_id", "author"]].reset_index(drop=True))
            value = classification_metrics(pred.author, pred.predicted_author, sorted(manifest.author.unique()))["macro_f1"]
            self.assertAlmostEqual(value, row.Validation_macro_f1, places=12)
            self.assertAlmostEqual(value - row.Full_validation_macro_f1, row.Delta_macro_f1, places=12)


if __name__ == "__main__":
    unittest.main()
