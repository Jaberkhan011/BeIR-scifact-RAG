"""Model-family input prefixes for dense retrieval embeddings."""


BGE_QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)


def resolve_embedding_prefixes(
    model_name: str,
    query_override: str | None = None,
    passage_override: str | None = None,
) -> tuple[str, str]:
    """Return query and passage prefixes, honoring explicit overrides."""

    normalized_name = model_name.lower()
    query_prefix = ""
    passage_prefix = ""

    if "e5" in normalized_name:
        query_prefix = "query: "
        passage_prefix = "passage: "
    elif "bge" in normalized_name and "bge-m3" not in normalized_name:
        query_prefix = BGE_QUERY_INSTRUCTION

    return (
        query_prefix if query_override is None else query_override,
        passage_prefix if passage_override is None else passage_override,
    )
