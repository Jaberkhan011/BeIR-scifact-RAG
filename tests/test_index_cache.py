import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from langchain_chroma import Chroma

from beir_scifact_rag.indexing import build
from beir_scifact_rag.indexing.build import (
    _add_dense_chunks_in_batches,
    _is_reusable_index,
)
from beir_scifact_rag.retrieval.bm25 import fingerprint_documents
from beir_scifact_rag.retrieval.dense import fingerprint_dense_chunks


@pytest.fixture
def saved_index(tmp_path):
    documents = [{"doc_id": "d1", "full_text": "Document text"}]
    chunks = [{"chunk_id": 0, "doc_id": "d1", "text": "Document text"}]
    config = {
        "index_schema_version": 3,
        "dataset": "scifact",
        "chunk_size": 800,
        "embedding_model": "model",
        "embedding_passage_prefix": "",
        "dense_vector_store": "chroma",
        "bm25_backend": "rank_bm25",
        "document_fingerprint": fingerprint_documents(documents),
        "dense_chunk_fingerprint": fingerprint_dense_chunks(chunks, "model"),
        "dense_num_chunks": 1,
        "embedding_dimension": 3,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "bm25.pkl").write_bytes(b"index")
    dense_store = Chroma(
        collection_name="dense_chunks",
        embedding_function=None,
        persist_directory=str(tmp_path / "chroma"),
        collection_metadata={"hnsw:space": "cosine"},
    )
    dense_store._collection.add(
        embeddings=[[0.1, 0.2, 0.3]],
        documents=["Document text"],
        metadatas=[{"chunk_id": 0, "doc_id": "d1", "title": "", "start_index": 0}],
        ids=["0"],
    )
    (tmp_path / "dense_chunks.json").write_text(
        json.dumps(chunks), encoding="utf-8"
    )
    (tmp_path / "documents.json").write_text(
        json.dumps(documents), encoding="utf-8"
    )
    return tmp_path, config


def test_reuses_complete_index_with_matching_config(saved_index):
    index_dir, config = saved_index

    assert _is_reusable_index(config, index_dir)


def test_rebuilds_index_when_config_differs(saved_index):
    index_dir, config = saved_index

    assert not _is_reusable_index({**config, "chunk_size": 400}, index_dir)


def test_rebuilds_index_when_artifact_is_missing(saved_index):
    index_dir, config = saved_index
    (index_dir / "bm25.pkl").unlink()

    assert not _is_reusable_index(config, index_dir)


def test_rebuilds_index_when_chroma_vector_store_is_missing(saved_index):
    index_dir, config = saved_index
    (index_dir / "chroma" / "chroma.sqlite3").unlink()

    assert not _is_reusable_index(config, index_dir)


def test_build_dense_chunks_persists_embeddings_to_chroma(tmp_path, monkeypatch):
    chunks = [
        {
            "chunk_id": 0,
            "doc_id": "d1",
            "title": "First",
            "text": "first chunk",
            "start_index": 0,
        },
        {
            "chunk_id": 1,
            "doc_id": "d2",
            "title": "Second",
            "text": "second chunk",
            "start_index": 0,
        },
    ]
    monkeypatch.setattr(build, "DB_DIR", tmp_path)
    monkeypatch.setattr(
        build,
        "embed_texts",
        lambda chunks, batch_size: np.asarray(
            [[1.0, 0.0], [0.0, 1.0]],
            dtype=np.float32,
        ),
    )

    dense_store, embedding_dimension = build.build_dense_chunks(chunks)

    assert embedding_dimension == 2
    assert dense_store._collection.count() == 2
    saved = dense_store._collection.get(include=["documents", "metadatas"])
    assert set(saved["documents"]) == {"first chunk", "second chunk"}
    assert {metadata["doc_id"] for metadata in saved["metadatas"]} == {"d1", "d2"}


def test_add_dense_chunks_splits_all_aligned_values_across_batches():
    chunks = [
        {
            "chunk_id": index,
            "doc_id": f"d{index}",
            "title": f"Title {index}",
            "text": f"chunk {index}",
            "start_index": index,
        }
        for index in range(3)
    ]
    embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    collection = Mock()

    _add_dense_chunks_in_batches(
        SimpleNamespace(_collection=collection),
        chunks,
        embeddings,
        batch_size=2,
    )

    calls = [call.kwargs for call in collection.add.call_args_list]
    assert [len(call["ids"]) for call in calls] == [2, 1]
    assert [record for call in calls for record in call["documents"]] == [
        chunk["text"] for chunk in chunks
    ]
    assert [record for call in calls for record in call["metadatas"]] == [
        {
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "title": chunk["title"],
            "start_index": chunk["start_index"],
        }
        for chunk in chunks
    ]
    assert [vector for call in calls for vector in call["embeddings"]] == (
        embeddings.tolist()
    )
    assert [identifier for call in calls for identifier in call["ids"]] == [
        str(chunk["chunk_id"]) for chunk in chunks
    ]


def test_rebuilds_index_when_saved_metadata_is_corrupt(saved_index):
    index_dir, config = saved_index
    (index_dir / "documents.json").write_text("[]", encoding="utf-8")

    assert not _is_reusable_index(config, index_dir)
