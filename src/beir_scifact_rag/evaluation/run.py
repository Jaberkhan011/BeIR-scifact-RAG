import json
import os
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pytrec_eval

from beir_scifact_rag.config import (
    BM25_B,
    BM25_K1,
    BM25_RRF_WEIGHT,
    CANDIDATE_K,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATASET_NAME,
    DENSE_RRF_WEIGHT,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_PASSAGE_PREFIX,
    EMBEDDING_QUERY_PREFIX,
    EVALUATION_K,
    PROJECT_ROOT,
    QRELS_PATH,
    QUESTIONS_PATH,
    RERANK_CANDIDATE_K,
    RERANKER_BATCH_SIZE,
    RERANKER_MAX_LENGTH,
    RERANKER_MODEL_NAME,
    RRF_K,
    TOP_K,
)
from beir_scifact_rag.evaluation.selection import (
    HYBRID_MODE,
    RERANKER_MODE,
    RERANKER_QUERY_LIMIT,
    resolve_qrels_path,
    select_evaluation_queries,
)
from beir_scifact_rag.retrieval.pipeline import (
    bm25_search,
    dense_search,
    hybrid_rerank_search,
    hybrid_search,
    get_reranker_device,
    load_cross_encoder,
    prepare_query_embedding_cache,
)

EVALUATION_MODE = os.getenv("EVALUATION_MODE", HYBRID_MODE).strip().lower()
if EVALUATION_MODE not in {HYBRID_MODE, RERANKER_MODE}:
    raise ValueError(
        f"Unknown EVALUATION_MODE {EVALUATION_MODE!r}; "
        f"choose {HYBRID_MODE!r} or {RERANKER_MODE!r}."
    )

EVALUATION_SPLIT = os.getenv("EVALUATION_SPLIT", "test").strip().lower()
QRELS_EVALUATION_PATH = resolve_qrels_path(QRELS_PATH.parent, EVALUATION_SPLIT)

# ============================================================
# Configuration
# ============================================================


def _resolve_eval_root(raw_value):
    if raw_value is None:
        return PROJECT_ROOT / "evaluation_results"

    value = str(raw_value).strip()
    if not value:
        return PROJECT_ROOT / "evaluation_results"

    path = Path(value)
    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


EVALUATION_ROOT = _resolve_eval_root(os.getenv("EVALUATION_ROOT"))
DATASET_OUTPUT_DIR = EVALUATION_ROOT / DATASET_NAME
DATASET_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = DATASET_OUTPUT_DIR / "aggregate.csv"
PER_QUERY_OUTPUT_PATH = DATASET_OUTPUT_DIR / "per_query.csv"
RUN_OUTPUT_PATH = DATASET_OUTPUT_DIR / "runs.json"
CONFIG_OUTPUT_PATH = DATASET_OUTPUT_DIR / "config.json"

EVALUATION_CUTOFFS = tuple(sorted({TOP_K, EVALUATION_K}))


# ============================================================
# Load queries
# ============================================================

questions_df = pd.read_parquet(QUESTIONS_PATH)
if not QRELS_EVALUATION_PATH.is_file():
    raise FileNotFoundError(
        f"Evaluation qrels for split {EVALUATION_SPLIT!r} were not found at "
        f"{QRELS_EVALUATION_PATH}. Download the dataset first."
    )
qrels_df = pd.read_parquet(QRELS_EVALUATION_PATH)

required_question_columns = {"_id", "title", "text"}
required_qrels_columns = (
    {"query-id", "corpus-ids"}
    if "corpus-ids" in qrels_df.columns
    else {"query-id", "corpus-id", "score"}
)

missing_questions = required_question_columns - set(questions_df.columns)
missing_qrels = required_qrels_columns - set(qrels_df.columns)

if missing_questions:
    raise ValueError(f"Missing columns in questions parquet: {missing_questions}")

if missing_qrels:
    raise ValueError(f"Missing columns in qrels parquet: {missing_qrels}")

# Normalize identifiers to strings.
questions_df["_id"] = questions_df["_id"].astype(str)

qrels_df["query-id"] = qrels_df["query-id"].astype(str)
if "corpus-id" in qrels_df.columns:
    qrels_df["corpus-id"] = qrels_df["corpus-id"].astype(str)

# Clean query text.
questions_df["title"] = questions_df["title"].fillna("").astype(str)

questions_df["text"] = questions_df["text"].fillna("").astype(str)

questions_df["query"] = (
    questions_df["title"].str.strip() + "\n" + questions_df["text"].str.strip()
).str.strip()

# Remove empty queries and duplicate query IDs.
questions_df = questions_df[questions_df["query"].str.len() > 0].drop_duplicates(
    subset="_id", keep="first"
)

queries = dict(
    zip(
        questions_df["_id"],
        questions_df["query"],
    )
)


# ============================================================
# Build qrels
# ============================================================

qrels = defaultdict(dict)

if "corpus-ids" in qrels_df.columns:
    for qid, doc_ids in zip(qrels_df["query-id"], qrels_df["corpus-ids"]):
        if pd.isna(qid):
            continue
        if not pd.api.types.is_list_like(doc_ids) or isinstance(doc_ids, (str, bytes)):
            raise ValueError(f"Expected a list of corpus IDs for qrels query {qid}.")
        for doc_id in doc_ids:
            if not pd.isna(doc_id):
                qrels[str(qid)][str(doc_id)] = 1
else:
    for qid, doc_id, score in zip(
        qrels_df["query-id"],
        qrels_df["corpus-id"],
        qrels_df["score"],
    ):
        if pd.isna(qid) or pd.isna(doc_id) or pd.isna(score):
            continue

        # SciFact relevance labels are integer grades.
        qrels[str(qid)][str(doc_id)] = int(float(score))

qrels = dict(qrels)

all_valid_qids, valid_qids = select_evaluation_queries(
    queries,
    qrels,
    EVALUATION_MODE,
)

if not all_valid_qids:
    raise ValueError("No evaluable queries found. Check query IDs and qrels IDs.")

query_embedding_cache_hit = prepare_query_embedding_cache(
    {qid: queries[qid] for qid in all_valid_qids}
)
if EVALUATION_MODE == RERANKER_MODE:
    load_cross_encoder()

print("=" * 70)
print("EVALUATION CONFIGURATION")
print("=" * 70)
print("Evaluation mode:", EVALUATION_MODE)
print("Queries loaded:", len(queries))
print("Qrels query IDs:", len(qrels))
print("Eligible queries:", len(all_valid_qids))
print("Queries evaluated:", len(valid_qids))
print("Query embedding cache hit:", query_embedding_cache_hit)
if EVALUATION_MODE == RERANKER_MODE:
    print("Reranker query limit:", RERANKER_QUERY_LIMIT)
print("TOP_K:", TOP_K)
print("EVALUATION_K:", EVALUATION_K)
print("CANDIDATE_K:", CANDIDATE_K)
print("Reranking candidate count:", RERANK_CANDIDATE_K)
print("RRF_K:", RRF_K)
print("RRF weights (BM25, dense):", BM25_RRF_WEIGHT, DENSE_RRF_WEIGHT)

run_config = {
    "dataset": DATASET_NAME,
    "evaluation_split": EVALUATION_SPLIT,
    "embedding_model": EMBEDDING_MODEL_NAME,
    "embedding_query_prefix": EMBEDDING_QUERY_PREFIX,
    "embedding_passage_prefix": EMBEDDING_PASSAGE_PREFIX,
    "dense_chunk_size": CHUNK_SIZE,
    "dense_chunk_overlap": CHUNK_OVERLAP,
    "bm25_backend": "rank_bm25",
    "bm25_k1": BM25_K1,
    "bm25_b": BM25_B,
    "bm25_tokenizer": "unicode-word-lowercase",
    "evaluation_mode": EVALUATION_MODE,
    "reranker_model": RERANKER_MODEL_NAME,
    "reranker_device": get_reranker_device(),
    "reranker_batch_size": RERANKER_BATCH_SIZE,
    "reranker_max_length": RERANKER_MAX_LENGTH,
    "top_k": TOP_K,
    "evaluation_cutoff_k": EVALUATION_K,
    "candidate_k": CANDIDATE_K,
    "retrieval_candidate_k": CANDIDATE_K,
    "rerank_candidate_k": RERANK_CANDIDATE_K,
    "rrf_k": RRF_K,
    "bm25_rrf_weight": BM25_RRF_WEIGHT,
    "dense_rrf_weight": DENSE_RRF_WEIGHT,
    "reranker_query_limit": (
        RERANKER_QUERY_LIMIT if EVALUATION_MODE == RERANKER_MODE else None
    ),
    "preembedded_query_count": len(all_valid_qids),
    "query_embedding_cache_hit": query_embedding_cache_hit,
    "evaluated_query_count": len(valid_qids),
}
with open(CONFIG_OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(run_config, f, indent=2)


# ============================================================
# Retrieval functions
# ============================================================


def unique_document_ranking(results, k=TOP_K):
    """
    Convert retrieved document results into a ranking of unique IDs.

    The first occurrence determines the rank.
    """

    if k <= 0:
        return []

    ranked_docs = []
    seen = set()

    for result in results:
        doc_id = str(result["doc_id"])

        if doc_id in seen:
            continue

        seen.add(doc_id)
        ranked_docs.append(doc_id)

        if len(ranked_docs) >= k:
            break

    return ranked_docs


def retrieve_bm25(query, k=TOP_K):
    """
    BM25 searches complete documents and returns document IDs.
    """

    results = bm25_search(
        query,
        k=max(CANDIDATE_K, k),
    )

    return unique_document_ranking(results, k=k)


def retrieve_dense(query, k=TOP_K):
    """
    Dense search returns complete documents, so the result
    list is already document-level.
    """

    results = dense_search(
        query,
        k=max(CANDIDATE_K, k),
    )

    return unique_document_ranking(results, k=k)


def retrieve_hybrid(query, k=TOP_K):
    """Evaluate document-level Reciprocal Rank Fusion."""

    results = hybrid_search(
        query,
        k=max(CANDIDATE_K, k),
        candidate_k=max(CANDIDATE_K, k),
    )

    return unique_document_ranking(results, k=k)


def retrieve_crossencoder_reranked(query, k=TOP_K):
    """Evaluate RRF followed by the local CrossEncoder."""

    results = hybrid_rerank_search(
        query,
        k=k,
        rerank_candidate_k=RERANK_CANDIDATE_K,
        reranker_backend="crossencoder",
        retrieval_candidate_k=CANDIDATE_K,
    )

    return unique_document_ranking(results, k=k)


# ============================================================
# Metric evaluator
# ============================================================


def evaluate_system(name, retriever, k=TOP_K):
    """
    Evaluate a retrieval system on the same fixed set of queries.

    Returns:
        aggregate_metrics: macro-averaged metrics
        per_query_metrics: one row per query
        run: TREC-style document ranking run
    """

    run = {}
    elapsed_seconds = 0.0
    failed_queries = []
    query_times = {}

    for position, qid in enumerate(valid_qids, start=1):
        query = queries[qid]

        start_time = time.perf_counter()

        try:
            ranked_docs = retriever(query, k=k)
        except Exception as exc:
            print(f"\n[{name}] Failed on query {qid}: {type(exc).__name__}: {exc}")
            failed_queries.append(qid)
            ranked_docs = []

        query_time_seconds = time.perf_counter() - start_time
        elapsed_seconds += query_time_seconds
        query_times[qid] = query_time_seconds

        # Defensive document-ID deduplication.
        ranked_docs = list(dict.fromkeys(str(doc_id) for doc_id in ranked_docs))[:k]

        # pytrec_eval expects document scores, with larger scores
        # corresponding to higher-ranked documents.
        run[qid] = {
            doc_id: float(k - rank + 1)
            for rank, doc_id in enumerate(ranked_docs, start=1)
        }

        if position % 50 == 0 or position == len(valid_qids):
            print(
                f"\r{name}: {position}/{len(valid_qids)} queries",
                end="",
                flush=True,
            )

    print()

    metric_names = {
        metric
        for cutoff in EVALUATION_CUTOFFS
        for metric in (
            f"P_{cutoff}",
            f"recall_{cutoff}",
            f"map_cut_{cutoff}",
            f"ndcg_cut_{cutoff}",
            f"success_{cutoff}",
        )
    }

    evaluator = pytrec_eval.RelevanceEvaluator(
        qrels,
        metric_names,
    )

    per_query_scores = evaluator.evaluate(run)

    # Keep all evaluated query IDs, including failed/empty runs.
    # This ensures that failures do not silently disappear
    # from the macro-average.
    per_query_rows = []

    for qid in valid_qids:
        scores = per_query_scores.get(qid, {})

        row = {
            "system": name,
            "query_id": qid,
            "num_relevant": sum(score > 0 for score in qrels[qid].values()),
            "retrieval_failed": qid in failed_queries,
            "query_time_s": query_times[qid],
        }
        for cutoff in EVALUATION_CUTOFFS:
            row.update(
                {
                    f"Precision@{cutoff}": scores.get(f"P_{cutoff}", 0.0),
                    f"Recall@{cutoff}": scores.get(f"recall_{cutoff}", 0.0),
                    f"MAP@{cutoff}": scores.get(f"map_cut_{cutoff}", 0.0),
                    f"NDCG@{cutoff}": scores.get(f"ndcg_cut_{cutoff}", 0.0),
                    f"Success@{cutoff}": scores.get(f"success_{cutoff}", 0.0),
                }
            )

        relevant_doc_ids = {
            doc_id for doc_id, relevance in qrels[qid].items() if relevance > 0
        }
        first_relevant_rank = next(
            (
                rank
                for rank, doc_id in enumerate(run[qid], start=1)
                if rank <= TOP_K and doc_id in relevant_doc_ids
            ),
            None,
        )
        row[f"MRR@{TOP_K}"] = 1.0 / first_relevant_rank if first_relevant_rank else 0.0
        per_query_rows.append(row)

    per_query_df = pd.DataFrame(per_query_rows)

    # Macro-average across the same query set.
    aggregate_metrics = {
        f"Precision@{cutoff}": per_query_df[f"Precision@{cutoff}"].mean()
        for cutoff in EVALUATION_CUTOFFS
    }
    for cutoff in EVALUATION_CUTOFFS:
        aggregate_metrics.update(
            {
                f"Recall@{cutoff}": per_query_df[f"Recall@{cutoff}"].mean(),
                f"MAP@{cutoff}": per_query_df[f"MAP@{cutoff}"].mean(),
                f"NDCG@{cutoff}": per_query_df[f"NDCG@{cutoff}"].mean(),
                f"Success@{cutoff}": per_query_df[f"Success@{cutoff}"].mean(),
            }
        )
    aggregate_metrics.update(
        {
            f"MRR@{TOP_K}": per_query_df[f"MRR@{TOP_K}"].mean(),
            "Avg query time (s)": elapsed_seconds / len(valid_qids),
            "P50 query time (s)": per_query_df["query_time_s"].median(),
            "P95 query time (s)": per_query_df["query_time_s"].quantile(0.95),
            "Queries": len(valid_qids),
            "Failed queries": len(failed_queries),
        }
    )

    return aggregate_metrics, per_query_df, run


# ============================================================
# Configure benchmark systems
# ============================================================

systems = {
    "BM25": retrieve_bm25,
    "Dense": retrieve_dense,
    "Hybrid Weighted RRF": retrieve_hybrid,
}

if EVALUATION_MODE == RERANKER_MODE:
    systems["Hybrid + Reranker"] = retrieve_crossencoder_reranked


# ============================================================
# Run benchmark
# ============================================================

aggregate_results = {}
all_per_query_results = []
all_runs = {}

for name, retriever in systems.items():
    print("\n" + "=" * 70)
    print("Evaluating:", name)
    print("=" * 70)

    metrics, per_query_df, run = evaluate_system(
        name=name,
        retriever=retriever,
        k=CANDIDATE_K,
    )

    aggregate_results[name] = metrics
    all_per_query_results.append(per_query_df)
    all_runs[name] = run

    print(pd.Series(metrics).to_string(float_format=lambda value: f"{value:.4f}"))


# ============================================================
# Display aggregate results
# ============================================================

results_df = pd.DataFrame.from_dict(
    aggregate_results,
    orient="index",
)

metric_columns = [
    metric
    for cutoff in EVALUATION_CUTOFFS
    for metric in (
        f"Precision@{cutoff}",
        f"Recall@{cutoff}",
        f"MAP@{cutoff}",
        f"NDCG@{cutoff}",
        f"Success@{cutoff}",
    )
]
metric_columns.extend(
    [
        f"MRR@{TOP_K}",
        "Avg query time (s)",
        "P50 query time (s)",
        "P95 query time (s)",
        "Queries",
        "Failed queries",
    ]
)

results_df = results_df[metric_columns]

print("\n" + "=" * 70)
print("FINAL RETRIEVAL RESULTS")
print("=" * 70)
print(results_df.round(4).to_string())


# ============================================================
# Save aggregate and per-query metrics
# ============================================================

results_df.to_csv(OUTPUT_PATH, index=True)

per_query_results_df = pd.concat(
    all_per_query_results,
    ignore_index=True,
)

per_query_results_df.to_csv(
    PER_QUERY_OUTPUT_PATH,
    index=False,
)


with open(RUN_OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(all_runs, f, indent=2)

print(f"\nDataset: {DATASET_NAME}")
print(f"Saved aggregate metrics to: {OUTPUT_PATH}")
print(f"Saved per-query metrics to: {PER_QUERY_OUTPUT_PATH}")
print(f"Saved runs to: {RUN_OUTPUT_PATH}")
print(f"Saved run config to: {CONFIG_OUTPUT_PATH}")
