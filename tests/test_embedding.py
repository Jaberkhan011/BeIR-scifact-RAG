import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from beir_scifact_rag.embedding import (
    BGE_QUERY_INSTRUCTION,
    resolve_embedding_prefixes,
)
from beir_scifact_rag.retrieval.dense import (
    SentenceTransformerEmbeddings,
    fingerprint_dense_chunks,
    load_or_create_query_embeddings,
)


class EmbeddingTests(unittest.TestCase):
    def test_e5_models_get_query_and_passage_prefixes(self):
        self.assertEqual(
            resolve_embedding_prefixes("intfloat/e5-base-v2"),
            ("query: ", "passage: "),
        )

    def test_bge_models_get_query_instruction_without_passage_prefix(self):
        self.assertEqual(
            resolve_embedding_prefixes("BAAI/bge-large-en-v1.5"),
            (BGE_QUERY_INSTRUCTION, ""),
        )

    def test_explicit_prefixes_override_model_defaults(self):
        self.assertEqual(
            resolve_embedding_prefixes(
                "intfloat/e5-small-v2",
                query_override="",
                passage_override="custom: ",
            ),
            ("", "custom: "),
        )

    def test_passage_prefix_is_part_of_embedding_cache_fingerprint(self):
        chunks = [{"chunk_id": 0, "doc_id": "d1", "text": "passage"}]

        self.assertNotEqual(
            fingerprint_dense_chunks(chunks, "model", "passage: "),
            fingerprint_dense_chunks(chunks, "model", ""),
        )

    def test_query_embeddings_are_saved_and_reused(self):
        class CountingModel:
            def __init__(self):
                self.calls = 0

            def encode(self, texts, **kwargs):
                self.calls += 1
                return np.asarray(
                    [
                        [float(len(text)), float(index + 1)]
                        for index, text in enumerate(texts)
                    ],
                    dtype=np.float32,
                )

        with TemporaryDirectory() as directory:
            cache_path = Path(directory) / "query_embeddings.npz"
            model = CountingModel()
            embedder = SentenceTransformerEmbeddings(
                model,
                query_prefix="query: ",
            )

            cache_hit = load_or_create_query_embeddings(
                {"q1": "alpha", "q2": "beta"},
                embedder,
                "model",
                cache_path,
            )

            self.assertFalse(cache_hit)
            self.assertEqual(model.calls, 1)
            self.assertTrue(cache_path.is_file())
            cached_alpha = embedder.embed_query("alpha")
            self.assertEqual(model.calls, 1)

            restored_model = CountingModel()
            restored_embedder = SentenceTransformerEmbeddings(
                restored_model,
                query_prefix="query: ",
            )
            cache_hit = load_or_create_query_embeddings(
                {"q1": "alpha", "q2": "beta"},
                restored_embedder,
                "model",
                cache_path,
            )

            self.assertTrue(cache_hit)
            self.assertEqual(restored_model.calls, 0)
            self.assertEqual(restored_embedder.embed_query("alpha"), cached_alpha)

            changed_model = CountingModel()
            changed_embedder = SentenceTransformerEmbeddings(
                changed_model,
                query_prefix="query: ",
            )
            cache_hit = load_or_create_query_embeddings(
                {"q1": "changed", "q2": "beta"},
                changed_embedder,
                "model",
                cache_path,
            )
            self.assertFalse(cache_hit)
            self.assertEqual(changed_model.calls, 1)


if __name__ == "__main__":
    unittest.main()
