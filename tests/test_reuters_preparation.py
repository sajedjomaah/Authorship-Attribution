"""Reuters preparation checks only: no model fitting or embedding generation."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from src.experiment_data import attach_texts
from src.guardian_audit import shingle_pairs
from src.reuters_preparation import (apply_exclusions, author_pattern, clean_text,
                                    exact_shingle_pairs, select_authors_and_split)

ROOT = Path(__file__).resolve().parents[1]


class ReutersUnitTests(unittest.TestCase):
    def test_narrow_cleaning_preserves_prose_and_paragraphs(self):
        names = author_pattern(["AliceSmith"])
        text = "Reuters said the newsroom was busy.\n\nBy contrast, nothing changed!\n"
        self.assertEqual(clean_text(text, names), (text, []))
        text = "Original prose. -- Alice Smith, London Newsroom +44 171 542 7717\n\n"
        cleaned, changes = clean_text(text, names)
        self.assertEqual(cleaned, "Original prose.\n\n")
        self.assertEqual(len(changes), 1)
        self.assertEqual(clean_text("Original prose. Air Cargo Newsroom Tel+44-171-542-7706 Fax+44-171-542-5017\n", names)[0], "Original prose.\n")
        cleaned, _ = clean_text("-- London Newsroom +44 171 542 7717 ($1=2 units)\n", names)
        self.assertEqual(cleaned, "($1=2 units)\n")
        self.assertEqual(clean_text("A &amp; B said \"yes\".\n", names)[0], "A & B said \"yes\".\n")
        self.assertEqual(clean_text("((202-898-8312))\n", names)[0], "\n")

    def test_sparse_duplicate_detection_matches_guardian(self):
        original = " ".join(f"word{i}" for i in range(100))
        texts = [original, original + " new ending", "different short text", " ", original.upper()]
        frame = pd.DataFrame({"record_id": list("abcde"), "author": ["author"] * 5,
                              "original_partition": ["C50train"] * 5, "topic": ["unused"] * 5, "text": texts})
        reference = shingle_pairs(frame, .8)
        actual = exact_shingle_pairs(frame)
        self.assertEqual(set(zip(reference.left, reference.right)), set(zip(actual.left, actual.right)))
        reference = reference.set_index(["left", "right"])
        for row in actual.itertuples():
            self.assertAlmostEqual(row.jaccard, reference.loc[(row.left, row.right), "jaccard"], places=12)
            self.assertAlmostEqual(row.containment, reference.loc[(row.left, row.right), "containment"], places=12)

    def test_cross_partition_reuse_quarantines_whole_group(self):
        records = pd.DataFrame({"record_id": ["a", "b", "c"], "author": ["author"] * 3,
            "original_partition": ["C50train", "C50train", "C50test"],
            "raw_sha256": ["1", "2", "3"], "recovered_sha256": ["1", "2", "3"],
            "clean_sha256": ["1", "2", "3"], "normalized_sha256": ["1", "2", "3"],
            "empty": [False] * 3, "controls": [""] * 3, "replacement_characters": [0] * 3,
            "html_like": [False] * 3, "remaining_author_name": [False] * 3, "remaining_email": [False] * 3})
        pairs = pd.DataFrame({"left": ["a", "b"], "right": ["b", "c"]})
        result = apply_exclusions(records, pairs)
        self.assertFalse(result.usable.any())
        self.assertEqual(result.duplicate_group.nunique(), 1)

    def test_selection_is_metadata_only_and_reproducible(self):
        rows = [dict(record_id=f"{partition}/{author}/{index:03}.txt", author=author,
                     original_partition=partition, usable=True)
                for author in [f"Author{i:02}" for i in range(14)]
                for partition in ["C50train", "C50test"] for index in range(50)]
        source = pd.DataFrame(rows)
        first, eligibility = select_authors_and_split(source)
        second, _ = select_authors_and_split(source.sample(frac=1, random_state=9))
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(sorted(first.author.unique()), [f"Author{i:02}" for i in range(13)])
        self.assertEqual(first.split.value_counts().to_dict(), {"test": 650, "train": 520, "validation": 130})
        self.assertTrue(first.loc[first.split.ne("test"), "original_partition"].eq("C50train").all())


class ReutersArtifactTests(unittest.TestCase):
    def test_prepared_manifest_and_source_hashes(self):
        directory = ROOT / "data/reuters_prepared"
        if not (directory / "summary.json").exists():
            self.skipTest("Reuters preparation artifacts are not present.")
        summary = json.loads((directory / "summary.json").read_text())
        self.assertFalse(summary["model_training_performed"])
        config = json.loads((ROOT / "configs/reuters_experiments.json").read_text())
        self.assertFalse(config["official_training_performed"])
        self.assertFalse(config["reuters_mpnet"])
        self.assertEqual(len(config["models"]), 6)
        self.assertEqual(config["split_counts"], summary["split_counts"])
        self.assertEqual(config["manifest_sha256"], summary["artifact_sha256"]["manifests\\reuters_13.csv"])
        self.assertEqual(hashlib.sha256((ROOT / "src/reuters_preparation.py").read_bytes()).hexdigest(), summary["preparation_code_sha256"])
        self.assertEqual(hashlib.sha256((directory / "preparation_policy.json").read_bytes()).hexdigest(), summary["policy_sha256"])
        for relative, expected in summary["artifact_sha256"].items():
            path = directory / relative.replace("\\", "/")
            if not path.exists():
                if relative.startswith("local"):
                    continue
                self.fail(f"Missing public artifact: {relative}")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        manifest = pd.read_csv(directory / "manifests/reuters_13.csv", keep_default_na=False)
        self.assertTrue(manifest.record_id.is_unique)
        self.assertEqual(manifest.author.nunique(), 13)
        self.assertEqual(manifest.split.value_counts().to_dict(), summary["split_counts"])
        self.assertTrue(manifest.loc[manifest.split.eq("test"), "original_partition"].eq("C50test").all())
        self.assertTrue(manifest.loc[manifest.split.ne("test"), "original_partition"].eq("C50train").all())
        for column in ["raw_sha256", "clean_sha256", "normalized_sha256", "duplicate_group"]:
            self.assertEqual(manifest.groupby(column).split.nunique().max(), 1)
        pool_path = directory / "local/primary_document_pool.jsonl"
        if pool_path.exists():
            pool = pd.read_json(pool_path, lines=True)
            joined = attach_texts(manifest, pool, "Reuters13")
            pd.testing.assert_frame_equal(joined[manifest.columns], manifest)
            self.assertFalse(joined.text.str.contains(r"[\w.+-]+@[\w.-]+", regex=True).any())
            self.assertFalse(joined.text.map(lambda text: bool(author_pattern(summary["selected_authors"]).search(text))).any())
            self.assertEqual(set(pool.record_id), set(manifest.record_id))
            pairs = pd.read_csv(ROOT / "audits/reuters_c50/tables/duplicate_reviews.csv")
            ids = set(manifest.record_id)
            self.assertFalse(any(left in ids and right in ids for left, right in zip(pairs.left, pairs.right)))
            # Independently compare every retained pair after joining, not just stored group IDs.
            self.assertTrue(exact_shingle_pairs(joined).empty)


if __name__ == "__main__":
    unittest.main()
