import unittest
from unittest.mock import patch
import numpy as np
from ranking import hybrid_rank
from semantic import fingerprint, similarities

class SemanticTests(unittest.TestCase):
    def test_dense_match_recovers_synonym_without_keyword_overlap(self):
        topics=[{'tag':'espresso','score':10},{'tag':'football','score':1000000}]
        result=hybrid_rank(topics,'coffee',{'espresso':.9,'football':.01},1)
        self.assertEqual(result[0]['tag'],'espresso')
        self.assertEqual(result[0]['bm25'],0)
        self.assertIn('semantic_similarity',result[0])

    def test_fingerprint_binds_order_and_content(self):
        a=[{'tag':'coffee'},{'tag':'tea'}]
        self.assertNotEqual(fingerprint(a),fingerprint(a[::-1]))
        self.assertEqual(fingerprint(a),fingerprint(a))

    @patch('semantic.INDEX')
    @patch('semantic.load_index')
    @patch('semantic.embed')
    def test_stale_index_rejected_before_paid_request(self, embed, load, path):
        path.exists.return_value=True
        load.return_value=(np.zeros((1,256)), 'wrong-fingerprint')
        with self.assertRaises(ValueError):
            similarities([{'tag':'coffee'}],'coffee','test-key')
        embed.assert_not_called()

    def test_dense_missing_uses_explicit_lexical_fallback(self):
        result=hybrid_rank([{'tag':'coffee','score':10}],'unknown',None)
        self.assertIn('no lexical match',result[0]['match_status'])
