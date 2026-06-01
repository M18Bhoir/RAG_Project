"""
Query Router Service — LangChain LCEL
Decides the retrieval strategy: DIRECT | ENHANCED | DECOMPOSED | CONVERSATIONAL

Chain: ChatPromptTemplate | ChatOllama | StrOutputParser | JSON extractor
"""
import os
from utils.llm_utils import load_prompt
from utils.chain_builder import build_json_chain

_DIR = os.path.dirname(__file__)
SYSTEM_PROMPT_PATH = os.path.join(_DIR, "../../prompts/query_router/system.txt")
HUMAN_PROMPT_PATH  = os.path.join(_DIR, "../../prompts/query_router/human.txt")

VALID_ROUTES = {"DIRECT", "ENHANCED", "DECOMPOSED", "CONVERSATIONAL"}


class QueryRouter:
    """
    LangChain LCEL chain that classifies a query into a retrieval route.

    Chain:
        {query} → ChatPromptTemplate → ChatOllama(phi3) → StrOutputParser → JSON
    """

    def __init__(self):
        system = load_prompt(SYSTEM_PROMPT_PATH)
        human  = load_prompt(HUMAN_PROMPT_PATH)
        # Build LCEL chain once at init — reused for every .route() call
        self._chain = build_json_chain(system, human)

    def route(self, query: str) -> dict:
        """
        Invoke the routing chain.

        Returns:
            {"route": "DIRECT"|"ENHANCED"|"DECOMPOSED"|"CONVERSATIONAL",
             "reason": str,
             "original_query": str}
        """
        try:
            result = self._chain.invoke({"query": query})
            route = str(result.get("route", "DIRECT")).upper()
            if route not in VALID_ROUTES:
                route = "DIRECT"
            return {
                "route": route,
                "reason": result.get("reason", ""),
                "original_query": query,
            }
        except Exception as e:
            return {
                "route": "DIRECT",
                "reason": f"Fallback — chain error: {e}",
                "original_query": query,
            }

