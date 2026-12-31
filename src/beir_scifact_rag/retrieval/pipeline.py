import json
import pickle

import torch
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder, SentenceTransformer

from beir_scifact_rag.config import (
    BM25_B,
    BM25_K1,
    BM25_RRF_WEIGHT,
    CANDIDATE_K,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATASET_NAME,
    DB_DIR,
    DENSE_RRF_WEIGHT,
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_PASSAGE_PREFIX,
    EMBEDDING_QUERY_PREFIX,
    RERANK_CANDIDATE_K,
    RERANKER_BATCH_SIZE,
    RERANKER_MAX_LENGTH,
    RERANKER_MODEL_NAME,
    RRF_K,
    TOP_K,
)
from beir_scifact_rag.retrieval.bm25 import (
    RankBM25Retriever,
    fingerprint_documents,
)
from beir_scifact_rag.retrieval.bm25 import (
    search_bm25 as search_document_bm25,
)
from beir_scifact_rag.retrieval.dense import (
    SentenceTransformerEmbeddings,
    fingerprint_dense_chunks,
    load_or_create_query_embeddings,
    rank_dense_chunk_hits,
)
from beir_scifact_rag.retrieval.rrf import weighted_reciprocal_rank_fusion

# ============================================================
# Configuration
# ============================================================

RERANKER_BACKEND = "crossencoder"
embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)


# ============================================================
# Load saved data
# ============================================================

with open(DB_DIR / "documents.json", encoding="utf-8") as f:
    documents = json.load(f)

with open(DB_DIR / "config.json", encoding="utf-8") as f:
    index_config = json.load(f)

print("Loaded documents:", len(documents))
print("Embedding model:", EMBEDDING_MODEL_NAME)
print("Reranker backend:", RERANKER_BACKEND)

if index_config.get("dataset") != DATASET_NAME:
    raise RuntimeError(
        f"The saved index is for dataset {index_config.get('dataset')!r}, "
        f"but {DATASET_NAME!r} is configured. Build the matching index."
    )

if index_config.get("bm25_index_type") != "documents":
    raise RuntimeError(
        "The saved BM25 index is not document-level. Rebuild the index "
        "to search full document abstracts."
    )

expected_bm25_config = {
    "bm25_backend": "rank_bm25",
    "bm25_k1": BM25_K1,
    "bm25_b": BM25_B,
    "bm25_tokenizer": "unicode-word-lowercase",
}
if any(
    index_config.get(key) != expected for key, expected in expected_bm25_config.items()
):
    raise RuntimeError(
        "The saved BM25 index uses different scoring/tokenization settings. "
        "Rebuild the index with the current configuration."
    )

if index_config.get("bm25_num_documents") != len(documents):
    raise ValueError(
        "BM25 index/document count mismatch: "
        f"{index_config.get('bm25_num_documents')!r} index entries versus "
        f"{len(documents)} documents. Rebuild the index."
    )

if index_config.get("document_fingerprint") != fingerprint_documents(documents):
    raise RuntimeError(
        "The saved BM25 index and document metadata are from different "
        "corpus versions. Rebuild the index."
    )

if index_config.get("dense_index_type") != "chunks":
    raise RuntimeError(
        "The saved dense index is not chunk-based. Rebuild the index with "
        "the configured recursive chunk size and overlap."
    )

if (
    index_config.get("chunk_size") != CHUNK_SIZE
    or index_config.get("chunk_overlap") != CHUNK_OVERLAP
):
    raise RuntimeError(
        "The saved dense index was built with different chunk settings. "
        "Rebuild the index or restore the matching configuration."
    )

with open(DB_DIR / "dense_chunks.json", encoding="utf-8") as f:
    dense_chunks = json.load(f)

if index_config.get("dense_num_chunks") != len(dense_chunks):
    raise ValueError(
        "Dense index/chunk metadata count mismatch: "
        f"{index_config.get('dense_num_chunks')!r} configured chunks versus "
        f"{len(dense_chunks)} metadata entries. Rebuild the index."
    )

if index_config.get("dense_chunk_fingerprint") != fingerprint_dense_chunks(
    dense_chunks,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_PASSAGE_PREFIX,
):
    raise RuntimeError(
        "The saved dense index and chunk metadata do not match. Rebuild the index."
    )

document_ids = {str(document["doc_id"]) for document in documents}
if any(str(chunk["doc_id"]) not in document_ids for chunk in dense_chunks):
    raise ValueError("Dense chunk metadata references an unknown document ID.")

with open(DB_DIR / "bm25.pkl", "rb") as f:
    saved = pickle.load(f)

bm25_index = saved["bm25_index"]
if not isinstance(bm25_index, RankBM25Retriever):
    raise RuntimeError("The saved BM25 index is not rank_bm25-backed. Rebuild it.")

dense_embedding_function = SentenceTransformerEmbeddings(
    embedding_model,
    query_prefix=EMBEDDING_QUERY_PREFIX,
    passage_prefix=EMBEDDING_PASSAGE_PREFIX,
    batch_size=EMBEDDING_BATCH_SIZE,
)
dense_vector_store = Chroma(
    collection_name="dense_chunks",
    embedding_function=dense_embedding_function,
    persist_directory=str(DB_DIR / "chroma"),
)
dense_chunk_count = dense_vector_store._collection.count()
print("Dense chunk vectors:", dense_chunk_count)

if dense_chunk_count != len(dense_chunks):
    raise ValueError(
        "Dense index/vector count mismatch: "
        f"{dense_chunk_count} vectors versus "
        f"{len(dense_chunks)} chunk metadata entries. Rebuild the index."
    )

if index_config.get("embedding_model") != EMBEDDING_MODEL_NAME:
    raise RuntimeError(
        "The saved dense index was built with "
        f"{index_config.get('embedding_model')!r}, but the configured model is "
        f"{EMBEDDING_MODEL_NAME!r}. Rebuild the index with build_index.py."
    )

if (
    index_config.get("embedding_query_prefix", "") != EMBEDDING_QUERY_PREFIX
    or index_config.get("embedding_passage_prefix", "") != EMBEDDING_PASSAGE_PREFIX
):
    raise RuntimeError(
        "The saved dense index uses different embedding prefixes. "
        "Rebuild the index or restore the matching prefix configuration."
    )


def prepare_query_embedding_cache(queries: dict[str, str]) -> bool:
    """Load or build the persistent query-vector cache used by dense retrieval."""

    return load_or_create_query_embeddings(
        queries,
        dense_embedding_function,
        EMBEDDING_MODEL_NAME,
        DB_DIR / "query_embeddings.npz",
    )


# ============================================================
# Optional local CrossEncoder
# ============================================================

cross_encoder = None
RERANKER_DEVICE = "not_loaded"


def load_cross_encoder() -> CrossEncoder:
    global cross_encoder, RERANKER_DEVICE

    if cross_encoder is None:
        if torch.cuda.is_available():
            RERANKER_DEVICE = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            RERANKER_DEVICE = "mps"
        else:
            RERANKER_DEVICE = "cpu"

        cross_encoder = CrossEncoder(
            RERANKER_MODEL_NAME,
            device=RERANKER_DEVICE,
            max_length=RERANKER_MAX_LENGTH,
        )
        RERANKER_DEVICE = str(cross_encoder.model.device)
        print("Loaded local CrossEncoder:", RERANKER_MODEL_NAME)
        print("CrossEncoder device:", RERANKER_DEVICE)
    return cross_encoder


def get_reranker_device() -> str:
    return RERANKER_DEVICE


# ============================================================
# Document lookup
# ============================================================

document_lookup = {str(doc["doc_id"]): doc for doc in documents}


def get_document_id(item):
    """Get the original document ID from a retrieved document."""

    value = item.get("doc_id")

    if value is None:
        raise KeyError(
            "Retrieved item has no doc_id. Ensure indexed document "
            "metadata includes its original document ID."
        )

    return str(value)


def get_full_document_text(doc):
    """Return the text used to represent a complete document."""

    text = doc.get("full_text")

    if text:
        return str(text)

    title = str(doc.get("title") or "")
    body = str(doc.get("text") or "")

    return f"{title}\n{body}".strip()


# ============================================================
# BM25 document retrieval
# ============================================================


def bm25_search(query, k=CANDIDATE_K):
    """Return full-document BM25 matches, with one result per document."""

    return search_document_bm25(query, bm25_index, documents, k=k)


# ============================================================
# Dense chunk retrieval with document aggregation
# ============================================================


def dense_search(query, k=CANDIDATE_K):
    """Rank documents by their best-matching dense chunk."""

    if dense_chunk_count == 0 or k <= 0:
        return []

    search_k = min(dense_chunk_count, k * 5)
    while True:
        matches = dense_vector_store.similarity_search_with_relevance_scores(
            query,
            k=search_k,
        )
        results = rank_dense_chunk_hits(
            [int(document.metadata["chunk_id"]) for document, _ in matches],
            [score for _, score in matches],
            dense_chunks,
            document_lookup,
            k,
        )
        if len(results) >= k or search_k == dense_chunk_count:
            return results
        search_k = min(dense_chunk_count, search_k * 2)


# ============================================================
# Reciprocal Rank Fusion
# ============================================================


def hybrid_search(
    query,
    k=TOP_K,
    candidate_k=CANDIDATE_K,
    rrf_k=RRF_K,
    bm25_weight=BM25_RRF_WEIGHT,
    dense_weight=DENSE_RRF_WEIGHT,
):
    """
    Fuse BM25 and dense rankings at the document level.

    Weighted RRF(doc) = sum_r weight_r / (rrf_k + rank_r(doc))
    """

    if k <= 0 or candidate_k <= 0:
        return []

    bm25_results = bm25_search(query, k=candidate_k)
    dense_results = dense_search(query, k=candidate_k)

    return weighted_reciprocal_rank_fusion(
        [bm25_results, dense_results],
        weights=[bm25_weight, dense_weight],
        rrf_k=rrf_k,
        k=k,
    )


# ============================================================
# Local CrossEncoder reranking
# ============================================================


def crossencoder_rerank(query, results, k=TOP_K):
    """Rerank documents using a local SentenceTransformers CrossEncoder."""

    if not results or k <= 0:
        return []

    encoder = load_cross_encoder()

    pairs = []

    for result in results:
        text = get_full_document_text(result)
        pairs.append((query, text))

    scores = encoder.predict(
        pairs,
        batch_size=RERANKER_BATCH_SIZE,
        show_progress_bar=False,
    )

    reranked = []

    for result, score in zip(results, scores):
        item = dict(result)
        item["rerank_score"] = float(score)
        item["reranker"] = "crossencoder"
        reranked.append(item)

    reranked.sort(
        key=lambda item: item["rerank_score"],
        reverse=True,
    )

    return reranked[:k]


# ============================================================
# Reranker selection
# ============================================================


def rerank_results(query, results, k=TOP_K, backend=None):
    """Rerank candidates with the configured local CrossEncoder."""

    backend = (backend or RERANKER_BACKEND).lower()

    if backend == "crossencoder":
        return crossencoder_rerank(query, results, k=k)

    raise ValueError("Only the local 'crossencoder' reranker is supported.")


# ============================================================
# Hybrid retrieval + reranking
# ============================================================


def hybrid_rerank_search(
    query,
    k=TOP_K,
    rerank_candidate_k=RERANK_CANDIDATE_K,
    reranker_backend=None,
    retrieval_candidate_k=CANDIDATE_K,
):
    """
    Retrieve a fixed-depth RRF ranking, then rerank only its top candidates.

    rerank_candidate_k controls the reranker pool; retrieval_candidate_k
    controls how deeply each retriever searches before fusion.
    """

    if k <= 0:
        return []
    if rerank_candidate_k <= 0 or retrieval_candidate_k <= 0:
        raise ValueError("Reranking and retrieval candidate depths must be positive.")

    candidates = hybrid_search(
        query,
        k=int(rerank_candidate_k),
        candidate_k=int(retrieval_candidate_k),
    )

    return rerank_results(
        query,
        candidates,
        k=k,
        backend=reranker_backend,
    )


# ============================================================
# Example
# ============================================================

if __name__ == "__main__":
    query = "How does the system perform document retrieval?"

    tests = [
        ("BM25 Full Documents", lambda q: bm25_search(q, k=5)),
        ("Dense Chunk Documents", lambda q: dense_search(q, k=5)),
        ("Hybrid Weighted RRF", lambda q: hybrid_search(q, k=5)),
        (
            "Hybrid + Local CrossEncoder",
            lambda q: hybrid_rerank_search(
                q,
                k=5,
                rerank_candidate_k=RERANK_CANDIDATE_K,
                retrieval_candidate_k=CANDIDATE_K,
                reranker_backend="crossencoder",
            ),
        ),
    ]

    for name, search_fn in tests:
        print(f"\n{'=' * 70}")
        print(name)

        try:
            results = search_fn(query)
        except Exception as exc:
            print(f"Search failed: {exc}")
            continue

        for rank, result in enumerate(results, start=1):
            score = result.get(
                "rerank_score",
                result.get(
                    "rrf_score",
                    result.get("score", 0.0),
                ),
            )

            print(f"\nRank: {rank} | Doc ID: {result['doc_id']} | Score: {score:.4f}")
            print("Title:", result.get("title", ""))
            print("Text:", result.get("text", "")[:250])
