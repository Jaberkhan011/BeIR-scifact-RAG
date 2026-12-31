"""Document-level BM25 search helpers."""

import hashlib
import math
import re
from typing import Any, Callable, Mapping, Sequence

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

from beir_scifact_rag.config import BM25_B, BM25_K1


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class RankBM25Retriever(BaseRetriever):
    """Rank-BM25 retriever that excludes documents without matching terms."""

    vectorizer: BM25Okapi
    docs: list[Document]
    k: int = 4
    preprocess_func: Callable[[str], list[str]] = _tokenize

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        tokens = self.preprocess_func(query)
        if not tokens:
            return []

        scores = self.vectorizer.get_scores(tokens)
        ranked_indexes = sorted(
            enumerate(scores),
            key=lambda item: item[1],
            reverse=True,
        )
        return [
            self.docs[index]
            for index, score in ranked_indexes
            if math.isfinite(float(score))
            and any(token in self.vectorizer.doc_freqs[index] for token in tokens)
        ][: self.k]


def build_bm25_retriever(
    documents: Sequence[Mapping[str, Any]],
    k: int,
) -> RankBM25Retriever:
    """Build a LangChain rank_bm25 retriever over complete documents."""

    if not documents:
        raise ValueError("Cannot build BM25: no documents available.")

    langchain_documents = [
        Document(
            page_content=str(document.get("full_text") or ""),
            metadata={
                "doc_id": str(document["doc_id"]),
                "title": str(document.get("title") or ""),
                "text": str(document.get("text") or ""),
                "full_text": str(document.get("full_text") or ""),
            },
        )
        for document in documents
    ]
    vectorizer = BM25Okapi(
        [_tokenize(document.page_content) for document in langchain_documents],
        k1=BM25_K1,
        b=BM25_B,
    )
    return RankBM25Retriever(
        vectorizer=vectorizer,
        docs=langchain_documents,
        k=k,
        preprocess_func=_tokenize,
    )


def fingerprint_documents(
    documents: Sequence[Mapping[str, Any]],
) -> str:
    """Fingerprint document order and full text for index alignment checks."""

    hasher = hashlib.sha256()
    for document in documents:
        hasher.update(str(document["doc_id"]).encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(str(document.get("full_text") or "").encode("utf-8"))
        hasher.update(b"\0")
    return hasher.hexdigest()


def search_bm25(
    query: str,
    index: RankBM25Retriever,
    documents: Sequence[Mapping[str, Any]],
    k: int = 100,
) -> list[dict[str, Any]]:
    """Return matching full-text documents ranked by BM25 score."""

    if not documents or k <= 0:
        return []

    results = []
    for result in index.model_copy(update={"k": min(k, len(documents))}).invoke(query):
        metadata = result.metadata
        results.append(
            {
                "doc_id": str(metadata["doc_id"]),
                "title": str(metadata.get("title") or ""),
                "text": str(metadata.get("text") or ""),
                "full_text": str(metadata.get("full_text") or result.page_content),
                "result_type": "document",
            }
        )
    return results
