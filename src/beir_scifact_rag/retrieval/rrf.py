"""Rank fusion helpers for document-level retrieval."""

from collections.abc import Mapping, Sequence
from typing import Any


def weighted_reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Mapping[str, Any]]],
    weights: Sequence[float],
    rrf_k: int,
    k: int,
) -> list[dict[str, Any]]:
    """Fuse ranked result lists using weighted reciprocal rank fusion."""

    if len(rankings) != len(weights):
        raise ValueError("Each ranking must have a corresponding weight.")
    if k <= 0:
        return []
    if rrf_k < 0:
        raise ValueError("rrf_k must be non-negative.")

    output_by_id: dict[str, dict[str, Any]] = {}
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights):
        seen_ids: set[str] = set()
        rank = 0
        for result in ranking:
            doc_id = str(result["doc_id"])
            if doc_id in seen_ids:
                continue
            seen_ids.add(doc_id)
            rank += 1
            if doc_id not in output_by_id:
                output_by_id[doc_id] = dict(result)
            else:
                output_by_id[doc_id].update(
                    {
                        key: value
                        for key, value in result.items()
                        if key not in output_by_id[doc_id]
                    }
                )
            scores[doc_id] = scores.get(doc_id, 0.0) + float(weight) / (rrf_k + rank)

    fused = []
    for doc_id, result in output_by_id.items():
        item = dict(result)
        item["rrf_score"] = scores[doc_id]
        fused.append(item)
    fused.sort(key=lambda result: result["rrf_score"], reverse=True)
    return fused[:k]
