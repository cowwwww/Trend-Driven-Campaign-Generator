import unittest
from scripts.evaluate import metrics

class EvaluationTests(unittest.TestCase):
    def test_perfect_ranking(self):
        result=metrics([{'tag':str(i)} for i in range(5)],set(map(str,range(5))))
        self.assertEqual(result['precision_at_5'],1)
        self.assertEqual(result['ndcg_at_5'],1)

    def test_early_relevant_hit_has_higher_discounted_gain(self):
        first=metrics([{'tag':'yes'},{'tag':'no'}],{'yes'})
        last=metrics([{'tag':'no'},{'tag':'yes'}],{'yes'})
        self.assertGreater(first['ndcg_at_5'],last['ndcg_at_5'])
        self.assertEqual(first['precision_at_5'],last['precision_at_5'])

    def test_duplicate_topic_tokens_raise_overlap(self):
        result=metrics([{'tag':'python coding'},{'tag':'coding python'}],set())
        self.assertEqual(result['token_overlap'],1)
