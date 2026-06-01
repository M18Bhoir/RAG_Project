"""
Reciprocal Rank Fusion (RRF) Reranker
Merges dense + sparse ranked lists into a single fused ranking.

Formula:  RRF(d) = Σ  1 / (k + rank_i(d))
          where k = 60 (standard constant), rank_i is 1-based rank in list i
"""
from typing import List, Dict, Any

from config import RRF_K, FINAL_TOP_K


def rrf_rerank(
    dense_results: List[Dict[str, Any]],
    sparse_results: List[Dict[str, Any]],
    top_k: int = FINAL_TOP_K,
    k: int = RRF_K,
) -> List[Dict[str, Any]]:
    """
    Fuse dense and sparse ranked lists using Reciprocal Rank Fusion.

    Args:
        dense_results:  List of dicts with "content", "metadata", "score"
        sparse_results: List of dicts with "content", "metadata", "score"
        top_k:          Number of final results to return
        k:              RRF constant (default 60)

    Returns:
        Fused + sorted list of doc dicts with added "rrf_score" and "sources" fields
    """
    # Map content fingerprint → accumulated RRF score + doc reference
    scores: Dict[str, Dict[str, Any]] = {}

    def _fp(doc: Dict) -> str:
        """Fingerprint = first 120 chars of content (dedup key)."""
        return doc["content"][:120].strip()

    def _accumulate(ranked_list: List[Dict], list_name: str):
        for rank, doc in enumerate(ranked_list, start=1):
            fp = _fp(doc)
            rrf_contrib = 1.0 / (k + rank)
            if fp not in scores:
                scores[fp] = {
                    "content": doc["content"],
                    "metadata": doc.get("metadata", {}),
                    "rrf_score": 0.0,
                    "sources": [],
                    "dense_score": 0.0,
                    "bm25_score": 0.0,
                }
            scores[fp]["rrf_score"] += rrf_contrib
            scores[fp]["sources"].append(list_name)
            if list_name == "dense":
                scores[fp]["dense_score"] = doc.get("score", 0.0)
            else:
                scores[fp]["bm25_score"] = doc.get("score", 0.0)

    _accumulate(dense_results, "dense")
    _accumulate(sparse_results, "bm25")

    # Sort by RRF score descending
    sorted_docs = sorted(scores.values(), key=lambda x: x["rrf_score"], reverse=True)

    # Tag with rank
    for i, doc in enumerate(sorted_docs):
        doc["rrf_rank"] = i + 1
        doc["sources"] = list(set(doc["sources"]))

    return sorted_docs[:top_k]
