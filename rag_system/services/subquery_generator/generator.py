"""
Sub-Query Generator Service — LangChain LCEL
Decomposes a complex query into 2–3 focused, independently retrievable sub-queries.

Chain: ChatPromptTemplate | ChatOllama | StrOutputParser | JSON extractor
"""
import os
from utils.llm_utils import load_prompt
from utils.chain_builder import build_json_chain
from config import MAX_SUB_QUERIES

_DIR = os.path.dirname(__file__)
SYSTEM_PROMPT_PATH = os.path.join(_DIR, "../../prompts/subquery_generator/system.txt")
HUMAN_PROMPT_PATH  = os.path.join(_DIR, "../../prompts/subquery_generator/human.txt")


class SubQueryGenerator:
    """
    LangChain LCEL chain that decomposes complex queries into sub-queries.

    Chain:
        {query} → ChatPromptTemplate → ChatOllama(phi3) → StrOutputParser → JSON
    """

    def __init__(self):
        system = load_prompt(SYSTEM_PROMPT_PATH)
        human  = load_prompt(HUMAN_PROMPT_PATH)
        self._chain = build_json_chain(system, human)

    def generate(self, query: str) -> dict:
        """
        Invoke the sub-query decomposition chain.

        Returns:
            {"original_query": str, "sub_queries": list[str]}
        """
        try:
            result = self._chain.invoke({"query": query})
            sub_queries = result.get("sub_queries", [query])
            # Enforce cap and guarantee non-empty
            sub_queries = [q for q in sub_queries if q.strip()][:MAX_SUB_QUERIES]
            if not sub_queries:
                sub_queries = [query]
            return {"original_query": query, "sub_queries": sub_queries}
        except Exception:
            return {"original_query": query, "sub_queries": [query]}

