"""Portable replay invariants; no official models are fitted by these tests."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json
import hashlib
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('portable_replay',ROOT/'scripts/reproduce_corrected.py')
replay=importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)

class PortableReplayTests(unittest.TestCase):
    def test_setup_from_extracted_folder_needs_no_git_and_excludes_private_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            source=Path(directory)/'extracted';source.mkdir()
            (source/'README.md').write_text('Public source')
            (source/'.git').write_text('Private worktree pointer')
            (source/'local').mkdir();(source/'local/private.txt').write_text('private')
            output=Path(directory)/'replay'
            with patch.object(replay,'ROOT',source):replay.setup(output,None)
            self.assertTrue((output/'reference/README.md').is_file())
            self.assertFalse((output/'reference/.git').exists())
            self.assertFalse((output/'reference/local').exists())
            self.assertFalse(json.loads((output/'replay.json').read_text())['training_executed'])
            with patch.object(replay,'ROOT',source),self.assertRaises(FileExistsError):replay.setup(output,None)
            with self.assertRaises(ValueError):replay.remove_scratch(source,output)
            self.assertTrue((source/'README.md').exists())
    def test_expensive_stages_require_opt_in_before_subprocess(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace=Path(directory)
            (workspace/'replay.json').write_text('{}')
            for stage in ['classical','neural','science','finalize']:
                with self.subTest(stage=stage),patch('sys.argv',['replay','--stage',stage,'--workspace',str(workspace)]),patch.object(replay,'run') as run:
                    with self.assertRaises(SystemExit):replay.main()
                    run.assert_not_called()
    def test_canonical_evidence_hashes_still_match(self):
        evidence=json.loads((ROOT/'deliverables/corrected/numerical_evidence.json').read_text())
        for name,digest in evidence['sources'].items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),digest,name)
    def test_cleanup_retains_canonical_outputs_and_no_removed_publication_files(self):
        import csv
        for row in csv.DictReader((ROOT/'docs/final_packaging/excluded_files.csv').open()):
            self.assertFalse((ROOT/row['path']).is_file(),row['path'])
        self.assertTrue((ROOT/'results/scientific_analysis_phase3/3B/learning_curve_runs.csv').is_file())
        self.assertTrue((ROOT/'results/scientific_analysis_phase3/3A/reuters').is_dir())
if __name__=='__main__':unittest.main()
