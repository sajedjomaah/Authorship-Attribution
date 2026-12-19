import unittest,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class PublicationPolicyTests(unittest.TestCase):
    def test_documented_notebook_view_is_clear(self):
        view=json.loads((ROOT/'PUBLICATION_VIEW.json').read_text())
        for name,digest in view['view_artifact_sha256'].items():
            path=ROOT/name
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),digest)
            if path.suffix!='.ipynb':continue
            for cell in json.loads(path.read_text(encoding='utf-8'))['cells']:
                if cell['cell_type']=='code':
                    self.assertEqual(cell['outputs'],[])
                    self.assertIsNone(cell['execution_count'])
