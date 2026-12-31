"""Evaluation modes and deterministic query selection."""

from collections.abc import Mapping
from pathlib import Path

HYBRID_MODE = "hybrid"
RERANKER_MODE = "reranker"
RERANKER_QUERY_LIMIT = 50
SUPPORTED_EVALUATION_SPLITS = ("test", "train")


def resolve_qrels_path(
    qrels_root: Path,
    split: str = "test",
) -> Path:
    """Resolve the split-specific qrels artifact, defaulting to test."""

    normalized_split = str(split).strip().lower()
    if normalized_split not in SUPPORTED_EVALUATION_SPLITS:
        raise ValueError(
            f"Unsupported evaluation split {split!r}; "
            f"choose one of {SUPPORTED_EVALUATION_SPLITS}."
        )

    return Path(qrels_root) / f"qrels_{normalized_split}.parquet"


def select_evaluation_queries(
    queries: Mapping[str, str],
    qrels: Mapping[str, Mapping[str, int]],
    mode: str,
) -> tuple[list[str], list[str]]:
    """Return all eligible IDs and the IDs to evaluate for the selected mode."""

    if mode not in {HYBRID_MODE, RERANKER_MODE}:
        raise ValueError(f"Unknown evaluation mode: {mode!r}")

    eligible_query_ids = sorted(
        query_id
        for query_id, relevant_docs in qrels.items()
        if query_id in queries and any(score > 0 for score in relevant_docs.values())
    )
    if mode == RERANKER_MODE:
        return eligible_query_ids, eligible_query_ids[:RERANKER_QUERY_LIMIT]
    return eligible_query_ids, eligible_query_ids
