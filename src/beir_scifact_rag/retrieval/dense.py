"""Chunk-level dense retrieval with document-level result aggregation."""

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from langchain_core.embeddings import Embeddings


class SentenceTransformerEmbeddings(Embeddings):
    """LangChain embedding adapter for the configured local model."""

    def __init__(
        self,
        model: Any,
        query_prefix: str = "",
        passage_prefix: str = "",
        batch_size: int = 16,
    ) -> None:
        self.model = model
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.batch_size = batch_size
        self._query_embedding_cache: dict[str, list[float]] = {}

    def _embed(self, texts: list[str], prefix: str) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self.model.encode(
            [f"{prefix}{text}" for text in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            truncate_dim=None,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, self.passage_prefix)

    def embed_query(self, text: str) -> list[float]:
        cached_embedding = self._query_embedding_cache.get(text)
        if cached_embedding is not None:
            return cached_embedding
        return self._embed([text], self.query_prefix)[0]

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._embed(texts, self.query_prefix), dtype=np.float32)

    def set_query_embeddings(self, embeddings: Mapping[str, Sequence[float]]) -> None:
        self._query_embedding_cache = {
            text: np.asarray(vector, dtype=np.float32).tolist()
            for text, vector in embeddings.items()
        }


def load_or_create_query_embeddings(
    queries: Mapping[str, str],
    embedding_function: SentenceTransformerEmbeddings,
    model_name: str,
    cache_path: Path,
) -> bool:
    """Load or persist query vectors; return whether a matching cache was used."""

    if not queries:
        raise ValueError("Cannot pre-embed an empty query set.")

    ordered_queries = sorted(
        (str(query_id), str(query)) for query_id, query in queries.items()
    )
    query_ids = [query_id for query_id, _ in ordered_queries]
    query_texts = [query for _, query in ordered_queries]
    fingerprint = _fingerprint_queries(
        ordered_queries,
        model_name,
        embedding_function.query_prefix,
    )
    metadata_path = cache_path.with_suffix(".json")

    if cache_path.is_file() and metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                raise ValueError("Query embedding metadata must be a JSON object.")
            with np.load(cache_path, allow_pickle=False) as cache:
                cached_ids = cache["query_ids"].astype(str).tolist()
                vectors = cache["embeddings"].astype(np.float32)

            if (
                metadata.get("schema_version") == 1
                and metadata.get("fingerprint") == fingerprint
                and metadata.get("model") == model_name
                and metadata.get("query_prefix") == embedding_function.query_prefix
                and cached_ids == query_ids
                and vectors.ndim == 2
                and len(vectors) == len(query_texts)
                and metadata.get("num_queries") == len(query_texts)
                and metadata.get("dimension") == vectors.shape[1]
                and vectors.shape[1] > 0
                and np.isfinite(vectors).all()
            ):
                embedding_function.set_query_embeddings(
                    dict(zip(query_texts, vectors))
                )
                print(f"Loaded cached query embeddings: {len(query_texts)}")
                return True
            print("Query embedding cache does not match. Recomputing.")
        except (EOFError, OSError, ValueError, KeyError) as exc:
            print(f"Query embedding cache is unreadable: {exc}. Recomputing.")
    elif cache_path.exists() or metadata_path.exists():
        print("Query embedding cache is incomplete. Recomputing.")

    vectors = embedding_function.embed_queries(query_texts)
    if (
        len(vectors) != len(query_texts)
        or vectors.ndim != 2
        or vectors.shape[1] == 0
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("Generated query embeddings are invalid.")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_cache_path = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary_cache_path,
        query_ids=np.asarray(query_ids, dtype=np.str_),
        embeddings=vectors,
    )
    os.replace(temporary_cache_path, cache_path)

    metadata = {
        "schema_version": 1,
        "fingerprint": fingerprint,
        "model": model_name,
        "query_prefix": embedding_function.query_prefix,
        "num_queries": len(query_texts),
        "dimension": int(vectors.shape[1]),
    }
    temporary_metadata_path = metadata_path.with_suffix(".tmp")
    temporary_metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_metadata_path, metadata_path)
    embedding_function.set_query_embeddings(dict(zip(query_texts, vectors)))
    print(f"Saved query embeddings: {len(query_texts)}")
    return False


def _fingerprint_queries(
    queries: Sequence[tuple[str, str]],
    model_name: str,
    query_prefix: str,
) -> str:
    hasher = hashlib.sha256()
    hasher.update(model_name.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(query_prefix.encode("utf-8"))
    hasher.update(b"\0")
    for query_id, query_text in queries:
        hasher.update(query_id.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(query_text.encode("utf-8"))
        hasher.update(b"\0")
    return hasher.hexdigest()


def fingerprint_dense_chunks(
    chunks: Sequence[Mapping[str, Any]],
    model_name: str,
    passage_prefix: str = "",
) -> str:
    """Fingerprint model, passage prefix, and ordered inputs for cache validation."""

    hasher = hashlib.sha256()
    hasher.update(model_name.encode("utf-8"))
    hasher.update(b"\0")
    hasher.update(passage_prefix.encode("utf-8"))
    hasher.update(b"\0")
    for chunk in chunks:
        hasher.update(str(chunk["chunk_id"]).encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(str(chunk["doc_id"]).encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(str(chunk["text"]).encode("utf-8"))
        hasher.update(b"\0")
    return hasher.hexdigest()


def rank_dense_chunk_hits(
    indices: Iterable[int],
    scores: Iterable[float],
    chunks: Sequence[Mapping[str, Any]],
    documents_by_id: Mapping[str, Mapping[str, Any]],
    k: int,
) -> list[dict[str, Any]]:
    """Collapse chunk scores to the best-scoring chunk for each document."""

    if k <= 0:
        return []

    best_hit_by_document: dict[
        str, tuple[Mapping[str, Any], Mapping[str, Any], float]
    ] = {}
    for raw_index, raw_score in zip(indices, scores):
        chunk_index = int(raw_index)
        score = float(raw_score)
        if (
            chunk_index < 0
            or chunk_index >= len(chunks)
            or not math.isfinite(score)
        ):
            continue

        chunk = chunks[chunk_index]
        document_id = str(chunk["doc_id"])
        document = documents_by_id.get(document_id)
        if document is None:
            continue

        previous = best_hit_by_document.get(document_id)
        if previous is None or score > previous[2]:
            best_hit_by_document[document_id] = (chunk, document, score)

    ranked_hits = sorted(
        best_hit_by_document.items(),
        key=lambda item: item[1][2],
        reverse=True,
    )[:k]

    return [
        {
            "doc_id": document_id,
            "title": document.get("title", ""),
            "text": document.get("text", ""),
            "full_text": document.get("full_text", ""),
            "result_type": "document",
            "score": score,
            "matched_chunk": chunk["text"],
            "matched_chunk_id": chunk["chunk_id"],
        }
        for document_id, (chunk, document, score) in ranked_hits
    ]
