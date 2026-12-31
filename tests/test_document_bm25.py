import unittest

from beir_scifact_rag.indexing.build import build_bm25, create_dense_chunks
from beir_scifact_rag.retrieval.bm25 import search_bm25
from beir_scifact_rag.retrieval.dense import rank_dense_chunk_hits


class DocumentBM25Tests(unittest.TestCase):
    def setUp(self):
        long_abstract = ("common research evidence " * 400) + "tailmarker"
        self.documents = [
            {
                "doc_id": "long-abstract",
                "title": "Long abstract",
                "text": long_abstract,
                "full_text": f"Long abstract\n{long_abstract}",
            },
            {
                "doc_id": "other-document",
                "title": "Other document",
                "text": "Different scientific evidence subject.",
                "full_text": "Other document\nDifferent scientific evidence subject.",
            },
        ]
        self.index = build_bm25(self.documents)

    def test_searches_full_abstract_as_one_document(self):
        results = search_bm25(
            "tailmarker",
            self.index,
            self.documents,
            k=10,
        )

        self.assertEqual([result["doc_id"] for result in results], ["long-abstract"])
        self.assertEqual(results[0]["result_type"], "document")
        self.assertIn("tailmarker", results[0]["full_text"])

    def test_returns_one_ranked_result_per_document(self):
        results = search_bm25(
            "evidence",
            self.index,
            self.documents,
            k=10,
        )
        document_ids = [result["doc_id"] for result in results]

        self.assertEqual(len(document_ids), 2)
        self.assertEqual(len(document_ids), len(set(document_ids)))

    def test_empty_or_nonmatching_queries_return_no_zero_score_documents(self):
        for query in ("the and of", "unmatchedtoken"):
            with self.subTest(query=query):
                self.assertEqual(
                    search_bm25(query, self.index, self.documents, k=10),
                    [],
                )

    def test_dense_chunks_split_full_text_with_source_offsets(self):
        long_text = ("A complete abstract sentence. " * 20).strip()
        document = {
            "doc_id": "chunked-document",
            "title": "Sample title",
            "text": long_text,
            "full_text": f"Sample title\n{long_text}",
        }

        chunk_size = 100
        chunks = create_dense_chunks(
            [document],
            chunk_size=chunk_size,
            chunk_overlap=60,
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(chunks[0]["text"].startswith("Sample title"))
        self.assertTrue(all(len(chunk["text"]) <= chunk_size for chunk in chunks))
        self.assertEqual(
            [chunk["chunk_id"] for chunk in chunks],
            list(range(len(chunks))),
        )
        self.assertTrue(all(chunk["doc_id"] == "chunked-document" for chunk in chunks))
        self.assertTrue(all(chunk["start_index"] >= 0 for chunk in chunks))
        self.assertTrue(
            all(
                left["start_index"] + len(left["text"]) > right["start_index"]
                for left, right in zip(chunks, chunks[1:])
            )
        )

    def test_dense_chunk_hits_aggregate_by_best_document_score(self):
        chunks = [
            {"chunk_id": 0, "doc_id": "doc-a", "text": "first passage"},
            {"chunk_id": 1, "doc_id": "doc-a", "text": "best passage"},
            {"chunk_id": 2, "doc_id": "doc-b", "text": "other passage"},
        ]
        documents = {
            "doc-a": {"doc_id": "doc-a", "title": "A", "full_text": "A body"},
            "doc-b": {"doc_id": "doc-b", "title": "B", "full_text": "B body"},
        }

        results = rank_dense_chunk_hits(
            indices=[0, 1, 2],
            scores=[0.8, 0.95, 0.85],
            chunks=chunks,
            documents_by_id=documents,
            k=2,
        )

        self.assertEqual([result["doc_id"] for result in results], ["doc-a", "doc-b"])
        self.assertEqual(results[0]["matched_chunk"], "best passage")
        self.assertEqual(results[0]["score"], 0.95)


if __name__ == "__main__":
    unittest.main()
