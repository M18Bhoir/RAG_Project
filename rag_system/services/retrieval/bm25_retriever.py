"""
BM25 Sparse Retriever — LangChain BaseRetriever Interface

Wraps rank_bm25.BM25Okapi as a LangChain-compatible retriever so it can be
composed with the Chroma dense retriever inside LangChain's EnsembleRetriever.
"""
from typing import List, Any

import numpy as np
from rank_bm25 import BM25Okapi
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from pydantic import Field

from config import BM25_TOP_K


def _tokenize(text: str) -> List[str]:
    return text.lower().split()


class BM25Retriever(BaseRetriever):
    """
    LangChain BaseRetriever backed by BM25Okapi.

    Must be initialised with a corpus via .from_documents() or .build_index()
    before calling .invoke() / .get_relevant_documents().
    """

    # Pydantic fields — required by BaseRetriever
    corpus_docs: List[dict] = Field(default_factory=list)
    top_k: int = Field(default=BM25_TOP_K)
    _bm25: Any = None    # non-pydantic private attribute

    class Config:
        arbitrary_types_allowed = True

    # ------------------------------------------------------------------ #
    #  Index Construction                                                  #
    # ------------------------------------------------------------------ #

    def build_index(self, documents: List[dict]):
        """
        Build/rebuild the BM25 index from a list of
        {"content": str, "metadata": dict} dicts.
        """
        self.corpus_docs = documents
        tokenized = [_tokenize(d["content"]) for d in documents]
        self._bm25 = BM25Okapi(tokenized) if tokenized else None

    # ------------------------------------------------------------------ #
    #  LangChain BaseRetriever interface                                   #
    # ------------------------------------------------------------------ #

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        """Called by LangChain's .invoke() and EnsembleRetriever."""
        return self._bm25_search(query, self.top_k)

    # ------------------------------------------------------------------ #
    #  Internal BM25 search                                               #
    # ------------------------------------------------------------------ #

    def _bm25_search(self, query: str, top_k: int) -> List[Document]:
        if self._bm25 is None or not self.corpus_docs:
            return []

        scores = self._bm25.get_scores(_tokenize(query))
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            doc = self.corpus_docs[idx]
            results.append(
                Document(
                    page_content=doc["content"],
                    metadata={**doc.get("metadata", {}), "bm25_score": float(scores[idx])},
                )
            )
        return results

    # ------------------------------------------------------------------ #
    #  Convenience — raw dict output (used by RRF helper)                 #
    # ------------------------------------------------------------------ #

    def retrieve_as_dicts(self, query: str, top_k: int = BM25_TOP_K) -> List[dict]:
        """Return results as plain dicts compatible with rrf_reranker."""
        docs = self._bm25_search(query, top_k)
        return [
            {
                "content": d.page_content,
                "metadata": d.metadata,
                "score": d.metadata.get("bm25_score", 0.0),
                "retrieval_type": "bm25",
            }
            for d in docs
        ]

