import unittest

from beir_scifact_rag.retrieval.rrf import weighted_reciprocal_rank_fusion


class ReciprocalRankFusionTests(unittest.TestCase):
    def test_fuses_unique_document_rankings_before_returning_results(self):
        bm25_results = [
            {"doc_id": "doc-a", "result_type": "document"},
            {"doc_id": "doc-b", "result_type": "document"},
        ]
        dense_results = [
            {"doc_id": "doc-a", "matched_chunk_id": 10, "matched_chunk": "a"},
            {"doc_id": "doc-a", "matched_chunk_id": 11, "matched_chunk": "a2"},
            {"doc_id": "doc-c", "matched_chunk_id": 12, "matched_chunk": "c"},
        ]

        results = weighted_reciprocal_rank_fusion(
            [bm25_results, dense_results],
            weights=[0.5, 0.5],
            rrf_k=0,
            k=3,
        )

        self.assertEqual([result["doc_id"] for result in results], ["doc-a", "doc-b", "doc-c"])
        self.assertEqual(len(results), len({result["doc_id"] for result in results}))
        self.assertEqual(results[0]["matched_chunk_id"], 10)
        self.assertAlmostEqual(results[0]["rrf_score"], 1.0)
        self.assertAlmostEqual(results[1]["rrf_score"], 0.25)
        self.assertAlmostEqual(results[2]["rrf_score"], 0.25)


if __name__ == "__main__":
    unittest.main()
