from __future__ import annotations

import unittest

from continuum.eval import evaluate_ranking, mrr_at_k, ndcg_at_k


class EvalMetricsTest(unittest.TestCase):
    def test_ndcg_perfect_ranking(self):
        rels = [2.0, 1.0, 0.0]
        self.assertAlmostEqual(ndcg_at_k(rels, rels), 1.0)

    def test_ndcg_zero_when_nothing_relevant(self):
        self.assertEqual(ndcg_at_k([0.0, 0.0], [0.0, 0.0]), 0.0)

    def test_mrr_first_relevant_position(self):
        self.assertEqual(mrr_at_k([0.0, 2.0, 1.0]), 0.5)
        self.assertEqual(mrr_at_k([1.0, 0.0]), 1.0)
        self.assertEqual(mrr_at_k([0.0, 0.0]), 0.0)

    def test_evaluate_ranking(self):
        result = evaluate_ranking(
            retrieved_ids=[10, 11, 12],
            relevance={10: 2.0, 12: 1.0},
            all_doc_rels=[2.0, 1.0, 0.0],
            dataset="unit",
        )
        self.assertEqual(result.dataset, "unit")
        self.assertEqual(result.mrr_at_10, 1.0)
        self.assertEqual(result.recall_at_10, 1.0)
        self.assertGreater(result.ndcg_at_10, 0.0)


if __name__ == "__main__":
    unittest.main()
