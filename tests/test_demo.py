"""New demo guards: real classical inference, corpus-free fallback and fixed examples."""
from pathlib import Path
import json,subprocess,sys,unittest
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demo.run_demo import infer,saved_prediction
from src.current_benchmark import load_current_protocol as load_protocol, corrected_directory
GUARDIAN_POOL="guardian_prepared_authorid_v1" if corrected_directory(ROOT) else "guardian_prepared"

class DemoTests(unittest.TestCase):
    @unittest.skipUnless((ROOT/f'data/{GUARDIAN_POOL}/local/primary_document_pool.jsonl').is_file() and (ROOT/'data/reuters_prepared/local/primary_document_pool.jsonl').is_file(),'Live integration requires separately obtained authorized local pools.')
    def test_classical_live_predictions_match_preserved_examples(self):
        examples=json.loads((ROOT/'demo/examples.json').read_text())
        for protocol,choices in examples.items():
            frames,_,_=load_protocol(ROOT,protocol,('test',));pool=frames['test'].set_index('record_id')
            method='stylometry' if protocol.startswith('guardian') else 'tfidf'
            for item in choices.values():
                labels,values=infer(pool.loc[item['record_id'],'text'],protocol,method)
                self.assertEqual(str(labels[values.argmax()]),saved_prediction(protocol,method,item['record_id'])['predicted_author'])
    def test_fallback_needs_neither_dataset_loader_nor_inference(self):
        example=json.loads((ROOT/'demo/examples.json').read_text())['guardian_A']['difficult']
        with patch('src.minilm_experiments.load_protocol',side_effect=AssertionError('No bodies')),patch('demo.run_demo.infer',side_effect=AssertionError('No models')):
            output=saved_prediction('guardian_A','tfidf',example['record_id'])
        self.assertIsNone(output['top_candidates']);self.assertIn('saved',output['execution'])
    def test_custom_text_cannot_be_claimed_as_saved_output(self):
        result=subprocess.run([sys.executable,'-B','demo/run_demo.py','--saved','--text','A synthetic sentence.'],cwd=ROOT,capture_output=True,text=True)
        self.assertEqual(result.returncode,2);self.assertIn('requires an official held-out example',result.stderr)
    def test_example_ids_match_frozen_case_rules_and_test_partitions(self):
        import pandas as pd
        cases=pd.read_csv(ROOT/'results/scientific_analysis_phase3/3E/selected_cases.csv');examples=json.loads((ROOT/'demo/examples.json').read_text())
        for protocol,choices in examples.items():
            dataset='guardian_prepared' if protocol.startswith('guardian') else 'reuters_prepared'
            filename='experiment_'+protocol[-1]+'.csv' if protocol.startswith('guardian') else 'reuters_13.csv'
            manifest=pd.read_csv(ROOT/'data'/dataset/'manifests'/filename);ids=set(manifest.loc[manifest.split.eq('test'),'record_id'])
            for role,category in [('correct','all_three_correct'),('difficult','at_least_two_wrong'),('recovered','tfidf_error_recovered_by_stylometry')]:
                expected=cases[(cases.protocol==protocol)&(cases.category==category)].iloc[0]
                self.assertEqual(choices[role]['record_id'],expected.record_id);self.assertIn(expected.record_id,ids)

if __name__=='__main__':unittest.main()
