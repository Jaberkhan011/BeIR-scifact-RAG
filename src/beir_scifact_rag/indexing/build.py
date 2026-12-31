import json
import os
import pickle
import shutil

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from beir_scifact_rag.config import (
    BM25_B,
    BM25_K1,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CORPUS_PATH,
    DATASET_NAME,
    DB_DIR,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_PASSAGE_PREFIX,
    EMBEDDING_QUERY_PREFIX,
)
from beir_scifact_rag.retrieval.bm25 import (
    RankBM25Retriever,
    build_bm25_retriever,
    fingerprint_documents,
)
from beir_scifact_rag.retrieval.dense import fingerprint_dense_chunks

# ============================================================
# Environment and configuration
# ============================================================

load_dotenv()

BATCH_SIZE = max(
    1,
    EMBEDDING_BATCH_SIZE,
)
CHROMA_ADD_BATCH_SIZE = 5_000
embedding_model = None


def local_embed_texts(texts, batch_size):
    global embedding_model
    if embedding_model is None:
        embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return embedding_model.encode(
        [f"{EMBEDDING_PASSAGE_PREFIX}{text}" for text in texts],
        batch_size=batch_size,
        normalize_embeddings=True,
        truncate_dim=None,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)


# Persistent cache of document embeddings.
EMBEDDING_CACHE_PATH = DB_DIR / "embedding_cache.npz"
EMBEDDING_CACHE_META_PATH = DB_DIR / "embedding_cache.json"

# ============================================================
# Load and clean corpus
# ============================================================


def load_corpus():
    df = pd.read_parquet(CORPUS_PATH)

    required = {"_id", "title", "text"}

    if not required.issubset(df.columns):
        raise ValueError(f"Corpus must contain columns: {required}")

    df["_id"] = df["_id"].astype(str)

    for col in ["title", "text"]:
        df[col] = df[col].fillna("").astype(str).str.strip()

        df[col] = df[col].replace(
            {
                "NaN": "",
                "nan": "",
                "None": "",
            }
        )

    df = df.drop_duplicates(subset="_id").reset_index(drop=True)

    df = df[(df["title"] != "") | (df["text"] != "")].reset_index(drop=True)

    return df


# ============================================================
# Prepare complete documents
# ============================================================


def create_documents(df):
    documents = []

    for _, row in df.iterrows():
        doc_id = str(row["_id"])
        title = row["title"]
        text = row["text"]

        full_text = f"{title}\n{text}".strip() if title else text

        documents.append(
            {
                "doc_id": doc_id,
                "title": title,
                "text": text,
                "full_text": full_text,
            }
        )

    return documents


def create_dense_chunks(
    documents,
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", ". ", " ", ""],
        add_start_index=True,
    )

    chunks = []
    for document in documents:
        dense_text = str(document["full_text"]).replace("\n", " ")
        split_documents = splitter.create_documents(
            [dense_text],
            metadatas=[
                {
                    "doc_id": str(document["doc_id"]),
                    "title": document["title"],
                }
            ],
        )
        for split_document in split_documents:
            chunks.append(
                {
                    "chunk_id": len(chunks),
                    "doc_id": str(document["doc_id"]),
                    "title": document["title"],
                    "text": split_document.page_content,
                    "start_index": split_document.metadata["start_index"],
                }
            )

    return chunks


# ============================================================
# Build BM25 document index
# ============================================================


def build_bm25(
    documents: list[dict[str, str]],
) -> RankBM25Retriever:
    return build_bm25_retriever(documents, k=100)


def _report_progress(fraction: float, message: str) -> None:
    print(f"INDEX_PROGRESS\t{fraction:.4f}\t{message}", flush=True)


def _index_config(documents, dense_chunks):
    return {
        "index_schema_version": 3,
        "dataset": DATASET_NAME,
        "embedding_backend": "sentence-transformers",
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_query_prefix": EMBEDDING_QUERY_PREFIX,
        "embedding_passage_prefix": EMBEDDING_PASSAGE_PREFIX,
        "num_documents": len(documents),
        "dense_index_type": "chunks",
        "dense_vector_store": "chroma",
        "dense_num_chunks": len(dense_chunks),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "dense_chunk_fingerprint": get_cache_fingerprint(dense_chunks),
        "bm25_index_type": "documents",
        "bm25_backend": "rank_bm25",
        "bm25_num_documents": len(documents),
        "bm25_k1": BM25_K1,
        "bm25_b": BM25_B,
        "bm25_tokenizer": "unicode-word-lowercase",
        "document_fingerprint": fingerprint_documents(documents),
    }


def _is_reusable_index(config, index_dir):
    config_path = index_dir / "config.json"
    try:
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Existing index config is unreadable: {exc}. Rebuilding.")
        return False

    if any(saved_config.get(key) != value for key, value in config.items()):
        print("Existing index config does not match. Rebuilding.")
        return False

    required_files = (
        index_dir / "bm25.pkl",
        index_dir / "chroma" / "chroma.sqlite3",
        index_dir / "dense_chunks.json",
        index_dir / "documents.json",
    )
    if not all(path.exists() for path in required_files):
        print("Existing index is incomplete. Rebuilding.")
        return False

    try:
        saved_documents = json.loads(
            (index_dir / "documents.json").read_text(encoding="utf-8")
        )
        saved_chunks = json.loads(
            (index_dir / "dense_chunks.json").read_text(encoding="utf-8")
        )
        documents_match = (
            fingerprint_documents(saved_documents) == config["document_fingerprint"]
        )
        chunks_match = (
            fingerprint_dense_chunks(
                saved_chunks,
                config["embedding_model"],
                config["embedding_passage_prefix"],
            )
            == config["dense_chunk_fingerprint"]
        )
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        print(f"Existing index metadata is unreadable: {exc}. Rebuilding.")
        return False

    if not documents_match or not chunks_match:
        print("Existing index metadata does not match. Rebuilding.")
        return False

    try:
        dense_store = Chroma(
            collection_name="dense_chunks",
            embedding_function=None,
            persist_directory=str(index_dir / "chroma"),
        )
        dense_count = dense_store._collection.count()
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"Existing dense index is unreadable: {exc}. Rebuilding.")
        return False

    if dense_count != config["dense_num_chunks"]:
        print("Existing dense index is inconsistent. Rebuilding.")
        return False
    return True


# ============================================================
# Persistent embedding cache
# ============================================================


def get_cache_fingerprint(chunks):
    return fingerprint_dense_chunks(
        chunks,
        EMBEDDING_MODEL_NAME,
        EMBEDDING_PASSAGE_PREFIX,
    )


def load_embedding_cache(chunks):
    """
    Load completed embeddings if they match the current chunk set/model.

    Returns:
        embeddings_by_index: dict[int, np.ndarray]
        dimension: int | None
    """

    if not (EMBEDDING_CACHE_PATH.exists() and EMBEDDING_CACHE_META_PATH.exists()):
        return {}, None

    try:
        with open(
            EMBEDDING_CACHE_META_PATH,
            encoding="utf-8",
        ) as f:
            metadata = json.load(f)

        expected_fingerprint = get_cache_fingerprint(chunks)

        if metadata.get("fingerprint") != expected_fingerprint:
            print(
                "Embedding cache does not match the current corpus/model. "
                "Starting a fresh cache."
            )
            return {}, None

        with np.load(
            EMBEDDING_CACHE_PATH,
            allow_pickle=False,
        ) as data:
            indices = data["indices"].astype(np.int64)
            vectors = data["vectors"].astype(np.float32)

        if len(indices) != len(vectors):
            print("Invalid embedding cache. Starting fresh.")
            return {}, None

        if (
            np.any(indices < 0)
            or np.any(indices >= len(chunks))
            or len(np.unique(indices)) != len(indices)
        ):
            print("Embedding cache indices are invalid. Starting fresh.")
            return {}, None

        if vectors.ndim != 2:
            print("Invalid embedding cache shape. Starting fresh.")
            return {}, None

        if not np.isfinite(vectors).all():
            print("Cache contains non-finite values. Starting fresh.")
            return {}, None

        cached = {
            int(index): vectors[position] for position, index in enumerate(indices)
        }

        dimension = vectors.shape[1]

        print(f"Resuming embedding cache: {len(cached)}/{len(chunks)} chunks embedded.")

        return cached, dimension

    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(f"Could not load embedding cache: {exc}")
        return {}, None


def save_embedding_cache(
    chunks,
    embeddings_by_index,
    dimension,
):
    """Atomically save completed chunk embeddings."""

    DB_DIR.mkdir(parents=True, exist_ok=True)

    indices = sorted(embeddings_by_index)

    if indices:
        vectors = np.vstack([embeddings_by_index[index] for index in indices]).astype(
            np.float32
        )
    else:
        vectors = np.empty(
            (0, dimension or 0),
            dtype=np.float32,
        )

    temp_npz = EMBEDDING_CACHE_PATH.with_suffix(".tmp.npz")

    np.savez_compressed(
        temp_npz,
        indices=np.asarray(indices, dtype=np.int64),
        vectors=vectors,
    )

    os.replace(
        temp_npz,
        EMBEDDING_CACHE_PATH,
    )

    metadata = {
        "model": EMBEDDING_MODEL_NAME,
        "fingerprint": get_cache_fingerprint(chunks),
        "num_cached_chunks": len(indices),
        "dimension": dimension,
    }

    temp_json = EMBEDDING_CACHE_META_PATH.with_suffix(".tmp")

    with open(
        temp_json,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metadata, f, indent=2)

    os.replace(
        temp_json,
        EMBEDDING_CACHE_META_PATH,
    )


# ============================================================
# Local SentenceTransformer embeddings
# ============================================================


def embed_batch(session, texts):
    """Backward-compatible helper for a single local embedding batch."""
    return local_embed_texts(texts, batch_size=len(texts))


def embed_texts(
    chunks,
    batch_size=BATCH_SIZE,
):
    """
    Embed dense chunks using SentenceTransformers.

    Completed batches are persisted, allowing interrupted indexing
    to resume without re-embedding successful chunks.
    """
    if not chunks:
        raise ValueError("Cannot embed an empty chunk list.")

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    texts = [str(chunk["text"]) for chunk in chunks]

    embeddings_by_index, dimension = load_embedding_cache(chunks)

    missing_indices = [
        index for index in range(len(texts)) if index not in embeddings_by_index
    ]

    print("Chunks requiring embeddings:", len(missing_indices))
    print("Embedding batch size:", batch_size)
    print("Embedding provider: SentenceTransformers")

    if missing_indices:
        for batch_start in range(0, len(missing_indices), batch_size):
            batch_indices = missing_indices[batch_start : batch_start + batch_size]
            batch_vectors = local_embed_texts(
                [texts[index] for index in batch_indices],
                batch_size=batch_size,
            )

            current_dimension = batch_vectors.shape[1]

            if dimension is not None and current_dimension != dimension:
                raise ValueError(
                    "Embedding dimension changed: "
                    f"expected {dimension}, "
                    f"received {current_dimension}."
                )

            dimension = current_dimension

            for index, vector in zip(
                batch_indices,
                batch_vectors,
            ):
                embeddings_by_index[index] = vector

            save_embedding_cache(
                chunks,
                embeddings_by_index,
                dimension,
            )

            completed = len(embeddings_by_index)
            _report_progress(
                0.4 + 0.5 * completed / len(chunks),
                f"Embedding dense chunks ({completed}/{len(chunks)})",
            )

    if len(embeddings_by_index) != len(chunks):
        raise RuntimeError(
            "Embedding process incomplete: "
            f"{len(embeddings_by_index)}/{len(chunks)} chunks."
        )

    if not missing_indices:
        _report_progress(0.9, "Dense embeddings already cached")

    embeddings = np.vstack(
        [embeddings_by_index[index] for index in range(len(chunks))]
    ).astype(np.float32)

    if not np.isfinite(embeddings).all():
        raise ValueError("Final embeddings contain NaN or infinite values.")

    if dimension is None or embeddings.shape[1] != dimension:
        raise ValueError("Final embedding dimensions are inconsistent.")

    return np.ascontiguousarray(
        embeddings,
        dtype=np.float32,
    )


# ============================================================
# Build dense chunk index
# ============================================================


def _add_dense_chunks_in_batches(dense_store, chunks, embeddings, batch_size):
    if batch_size <= 0:
        raise ValueError("Chroma add batch size must be greater than zero.")

    for batch_start in range(0, len(chunks), batch_size):
        batch_end = batch_start + batch_size
        batch_chunks = chunks[batch_start:batch_end]
        dense_store._collection.add(
            embeddings=embeddings[batch_start:batch_end].tolist(),
            documents=[str(chunk["text"]) for chunk in batch_chunks],
            metadatas=[
                {
                    "chunk_id": int(chunk["chunk_id"]),
                    "doc_id": str(chunk["doc_id"]),
                    "title": str(chunk["title"]),
                    "start_index": int(chunk["start_index"]),
                }
                for chunk in batch_chunks
            ],
            ids=[str(chunk["chunk_id"]) for chunk in batch_chunks],
        )


def build_dense_chunks(chunks):
    if not chunks:
        raise ValueError("Cannot build dense index: no chunks available.")

    embeddings = embed_texts(
        chunks,
        batch_size=BATCH_SIZE,
    )

    if len(embeddings) != len(chunks):
        raise ValueError("Embedding count does not match chunk count.")

    chroma_dir = DB_DIR / "chroma"
    if chroma_dir.exists():
        shutil.rmtree(chroma_dir)
    dense_store = Chroma(
        collection_name="dense_chunks",
        embedding_function=None,
        persist_directory=str(chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )
    _add_dense_chunks_in_batches(
        dense_store,
        chunks,
        embeddings,
        batch_size=CHROMA_ADD_BATCH_SIZE,
    )
    return dense_store, int(embeddings.shape[1])


# ============================================================
# Save JSON
# ============================================================


def save_json(path, data):
    with open(
        path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2,
        )


# ============================================================
# Main
# ============================================================


def main():
    DB_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    _report_progress(0.02, "Loading corpus")
    print("Loading corpus...")
    df = load_corpus()
    print("Corpus documents:", len(df))

    _report_progress(0.08, "Preparing documents")
    print("\nPreparing complete documents...")
    documents = create_documents(df)
    print("Complete documents:", len(documents))

    _report_progress(0.1, "Creating dense chunks")
    print("\nCreating recursive dense chunks...")
    dense_chunks = create_dense_chunks(documents)
    print("Total dense chunks:", len(dense_chunks))

    config = _index_config(documents, dense_chunks)
    if _is_reusable_index(config, DB_DIR):
        print("INDEX_CACHE_HIT", flush=True)
        _report_progress(1.0, "Reusing existing index")
        print(f"Reused index: {DB_DIR.resolve()}")
        return

    _report_progress(0.12, "Building BM25 index")
    print("\nBuilding full-document BM25 index...")
    bm25_index = build_bm25(documents)
    _report_progress(0.3, "BM25 index complete")

    _report_progress(0.4, "Building dense index")
    print("\nBuilding local SentenceTransformers dense chunk index...")
    dense_store, embedding_dimension = build_dense_chunks(dense_chunks)

    _report_progress(0.95, "Saving indexes")
    print("\nSaving indexes...")

    with open(DB_DIR / "bm25.pkl", "wb") as f:
        pickle.dump(
            {
                "bm25_index": bm25_index,
            },
            f,
        )

    for legacy_name in ("dense_chunks.faiss", "dense_documents.faiss"):
        legacy_index = DB_DIR / legacy_name
        if legacy_index.exists():
            legacy_index.unlink()

    save_json(
        DB_DIR / "dense_chunks.json",
        dense_chunks,
    )

    save_json(
        DB_DIR / "documents.json",
        documents,
    )

    config.update(
        {
            "embedding_dimension": embedding_dimension,
            "normalized_embeddings": True,
            "embedding_model_saved": False,
            "embedding_batch_size": BATCH_SIZE,
        }
    )

    save_json(
        DB_DIR / "config.json",
        config,
    )

    print("\n" + "=" * 55)
    print("INDEX CONSTRUCTION COMPLETED")
    print("=" * 55)
    print("Documents:", len(documents))
    print("BM25 document entries:", len(documents))
    print("Dense chunk vectors:", dense_store._collection.count())
    print("Embedding dimension:", embedding_dimension)
    print("Embedding model:", EMBEDDING_MODEL_NAME)
    print("Database:", DB_DIR.resolve())
    print("Dense chunks:", len(dense_chunks))
    print("Embedding cache:", EMBEDDING_CACHE_PATH)
    _report_progress(1.0, "Index build complete")


if __name__ == "__main__":
    main()
