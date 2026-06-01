"""
LLM Reranker Service — LangChain LCEL
Cross-encoder style relevance scoring using phi3 via a LangChain chain.

Chain: ChatPromptTemplate | ChatOllama | StrOutputParser | JSON extractor
"""
import os
from typing import List, Dict, Any

from utils.llm_utils import load_prompt
from utils.chain_builder import build_json_chain

_DIR = os.path.dirname(__file__)
SYSTEM_PROMPT_PATH = os.path.join(_DIR, "../../prompts/reranker/system.txt")
HUMAN_PROMPT_PATH  = os.path.join(_DIR, "../../prompts/reranker/human.txt")


class LLMReranker:
    """
    LangChain LCEL chain that scores each candidate chunk for relevance (0–10).

    Chain:
        {query, chunk} → ChatPromptTemplate → ChatOllama(phi3) → StrOutputParser → JSON
    """

    def __init__(self):
        system = load_prompt(SYSTEM_PROMPT_PATH)
        human  = load_prompt(HUMAN_PROMPT_PATH)
        self._chain = build_json_chain(system, human)

    def score_chunk(self, query: str, chunk: str) -> Dict[str, Any]:
        """Score a single chunk's relevance to the query (0–10)."""
        try:
            result = self._chain.invoke({
                "query": query,
                "chunk": chunk[:800],   # cap to avoid context overflow
            })
            return {
                "score": float(result.get("score", 5)),
                "reason": result.get("reason", ""),
            }
        except Exception:
            return {"score": 5.0, "reason": "scoring failed — defaulting to 5"}

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Score all candidates via the LCEL chain and return top_k by score.
        Each output doc gains "llm_score" and "llm_reason" fields.
        """
        scored = []
        for doc in candidates:
            scoring = self.score_chunk(query, doc["content"])
            enriched = {**doc, "llm_score": scoring["score"], "llm_reason": scoring["reason"]}
            scored.append(enriched)

        scored.sort(key=lambda x: x["llm_score"], reverse=True)
        return scored[:top_k]

