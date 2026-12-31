import unittest
from pathlib import Path

from beir_scifact_rag.evaluation.selection import (
    HYBRID_MODE,
    RERANKER_MODE,
    RERANKER_QUERY_LIMIT,
    resolve_qrels_path,
    select_evaluation_queries,
)


class EvaluationSelectionTests(unittest.TestCase):
    def setUp(self):
        self.queries = {f"q{index:03d}": f"query {index}" for index in range(60)}
        self.qrels = {query_id: {"doc-1": 1} for query_id in self.queries}

    def test_hybrid_mode_selects_all_eligible_queries(self):
        eligible, selected = select_evaluation_queries(
            self.queries,
            self.qrels,
            HYBRID_MODE,
        )

        self.assertEqual(len(eligible), 60)
        self.assertEqual(selected, eligible)

    def test_reranker_mode_uses_first_50_sorted_queries(self):
        eligible, selected = select_evaluation_queries(
            self.queries,
            self.qrels,
            RERANKER_MODE,
        )

        self.assertEqual(len(eligible), 60)
        self.assertEqual(len(selected), RERANKER_QUERY_LIMIT)
        self.assertEqual(selected, [f"q{index:03d}" for index in range(50)])

    def test_queries_without_positive_qrels_are_not_evaluated(self):
        qrels = {**self.qrels, "q000": {"doc-1": 0}}

        _, selected = select_evaluation_queries(self.queries, qrels, HYBRID_MODE)

        self.assertNotIn("q000", selected)

    def test_unknown_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown evaluation mode"):
            select_evaluation_queries(self.queries, self.qrels, "other")

    def test_qrels_path_defaults_to_test_split(self):
        root = Path("datasets/scifact")

        self.assertEqual(
            resolve_qrels_path(root),
            root / "qrels_test.parquet",
        )

    def test_qrels_path_supports_explicit_train_split(self):
        root = Path("datasets/scifact")

        self.assertEqual(
            resolve_qrels_path(root, "train"),
            root / "qrels_train.parquet",
        )

    def test_qrels_path_rejects_unknown_split(self):
        with self.assertRaisesRegex(ValueError, "Unsupported evaluation split"):
            resolve_qrels_path(Path("datasets/scifact"), "dev")


if __name__ == "__main__":
    unittest.main()
