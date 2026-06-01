"""
Query Enhancer Service — LangChain LCEL
Enriches vague/ambiguous queries with domain-relevant HR terminology.

Chain: ChatPromptTemplate | ChatOllama | StrOutputParser | JSON extractor
"""
import os
from utils.llm_utils import load_prompt
from utils.chain_builder import build_json_chain

_DIR = os.path.dirname(__file__)
SYSTEM_PROMPT_PATH = os.path.join(_DIR, "../../prompts/query_enhancer/system.txt")
HUMAN_PROMPT_PATH  = os.path.join(_DIR, "../../prompts/query_enhancer/human.txt")


class QueryEnhancer:
    """
    LangChain LCEL chain that rewrites a vague query into a precise search query.

    Chain:
        {query} → ChatPromptTemplate → ChatOllama(phi3) → StrOutputParser → JSON
    """

    def __init__(self):
        system = load_prompt(SYSTEM_PROMPT_PATH)
        human  = load_prompt(HUMAN_PROMPT_PATH)
        self._chain = build_json_chain(system, human)

    def enhance(self, query: str) -> dict:
        """
        Invoke the enhancement chain.

        Returns:
            {"original_query": str, "enhanced_query": str, "keywords": list[str]}
        """
        try:
            result = self._chain.invoke({"query": query})
            return {
                "original_query": query,
                "enhanced_query": result.get("enhanced_query", query),
                "keywords": result.get("keywords", []),
            }
        except Exception:
            return {
                "original_query": query,
                "enhanced_query": query,
                "keywords": [],
            }

