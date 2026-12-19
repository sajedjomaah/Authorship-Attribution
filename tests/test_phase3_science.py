"""Scientific invariants; synthetic fixtures do not alter official experiments."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score
from src.phase3_methods import check_protocol,nested_subsets,choose
from src.phase3_transformations import ContentMasker,LETTERS,strip_formatting
from src.phase3_bootstrap import stratified_weights,resampled_metrics
from src.phase3_diagnostics import variance_statistics
from src.phase3_errors import select_cases
from src.stylometric_features import extract_features,WORD_PATTERN


class ScientificTests(unittest.TestCase):
    def require_masker(self):
        try:
            return ContentMasker()
        except LookupError:
            self.skipTest("POS masking requires separately acquired NLTK tagger and Punkt resources.")

    def test_mask_determinism_punctuation_numbers_and_auxiliaries(self):
        self.masker=self.require_masker()
        text="Alice carefully writes reports, but she has not finished. They can't leave 2026!"
        a,info=self.masker.transform(text);b,_=self.masker.transform(text)
        self.assertEqual(a,b);self.assertEqual(LETTERS.sub('',a),LETTERS.sub('',text))
        self.assertEqual(len(WORD_PATTERN.findall(a)),len(WORD_PATTERN.findall(text)))
        for token in ['has','not',"can't",'2026']:self.assertIn(token,a)
        curly="She\u2019s writing. They can\u2019t finish."
        transformed,_=self.masker.transform(curly)
        self.assertIn("She\u2019s",transformed);self.assertIn("can\u2019t",transformed)
        self.assertGreater(info['masked_tokens'],0)

    def test_preserved_style_groups_with_original_denominators(self):
        self.masker=self.require_masker()
        text="Alice writes long reports. The well-known author isn't finished; she has 12 drafts."
        transformed,_=self.masker.transform(text);first=extract_features(text);second=extract_features(transformed)
        for name in first:
            if name.startswith('function_') or name.startswith('sentence_words_'):self.assertAlmostEqual(first[name],second[name])
            if name.startswith('punct_') or name=='punctuation_char_ratio':self.assertAlmostEqual(first[name],second[name]*len(transformed)/len(text))

    def test_nested_author_subsets(self):
        frame=pd.DataFrame([dict(record_id=f'{a}_{i}',author=f'a{a}') for a in range(13) for i in range(4)])
        subsets=nested_subsets(frame,42);previous=set()
        for fraction,value in subsets.items():
            self.assertEqual(value.author.nunique(),13);self.assertTrue(previous<=set(value.record_id));previous=set(value.record_id)
        self.assertEqual([len(v) for v in subsets.values()],[13,26,39,52])
        self.assertEqual(subsets[.25].record_id.tolist(),nested_subsets(frame,42)[.25].record_id.tolist())

    def test_bootstrap_matches_sklearn_explicit_fixed_labels(self):
        labels=['a','b','c'];truth=np.array(['a','a','b','b','c','c']);pred=np.array(['a','b','b','c','c','c'])
        weights=stratified_weights(truth,labels,20,2027);same=stratified_weights(truth,labels,20,2027)
        np.testing.assert_array_equal(weights,same)
        measured=resampled_metrics(truth,pred,labels,weights)
        for i,w in enumerate(weights):
            ids=np.repeat(np.arange(len(truth)),w)
            self.assertAlmostEqual(measured['accuracy'][i],accuracy_score(truth[ids],pred[ids]))
            self.assertAlmostEqual(measured['macro_f1'][i],f1_score(truth[ids],pred[ids],labels=labels,average='macro',zero_division=0))
            for label in labels:self.assertEqual(w[truth==label].sum(),2)

    def test_paired_identical_predictions_have_exact_zero_difference(self):
        labels=['a','b'];y=np.array(['a','a','b','b']);p=np.array(['b','a','a','b']);w=stratified_weights(y,labels,50,42)
        one=resampled_metrics(y,p,labels,w);two=resampled_metrics(y,p,labels,w)
        for k in one:np.testing.assert_array_equal(one[k]-two[k],np.zeros(50))

    def test_generic_selector_never_reads_test_and_supports_three_topics(self):
        labels=['Politics','UK','World'];frames={'train':pd.DataFrame(dict(record_id=[str(i) for i in range(6)],topic=labels*2)),
            'validation':pd.DataFrame(dict(record_id=['v1','v2','v3'],topic=labels)),'test':object()}
        matrices={'train':np.vstack([np.eye(3),np.eye(3)]),'validation':np.eye(3),'test':object()}
        with tempfile.TemporaryDirectory() as directory:
            run=choose(matrices,frames,labels,Path(directory)/'run',False,target='topic')
            self.assertFalse(run['selection']['test_used']);self.assertEqual(run['selection']['selected_C'],.1)

    def test_case_selection_order_invariant_and_formatting_bounded(self):
        frame=pd.DataFrame(dict(record_id=['c','a','b']))
        first,n=select_cases(frame,'guardian_A','fixture',np.array([True]*3))
        second,_=select_cases(frame.iloc[::-1],'guardian_A','fixture',np.array([True]*3))
        self.assertEqual(first.record_id.tolist(),second.record_id.tolist());self.assertEqual(n,3)
        text='<b>A</b><br>B &amp; C <unknown>X</unknown>'
        self.assertEqual(strip_formatting(text),'A\nB & C <unknown>X</unknown>')
        self.assertEqual(strip_formatting('No markup here.'),'No markup here.')

    def test_variance_decomposition_and_protocol_hash(self):
        z=np.array([[0.],[0.],[2.],[2.]])
        between,within,eta=variance_statistics(z,['a','a','b','b'])
        np.testing.assert_allclose(between,[1]);np.testing.assert_allclose(within,[0]);np.testing.assert_allclose(eta,[1])
        self.assertEqual(len(check_protocol()),64)


if __name__=='__main__':unittest.main()
