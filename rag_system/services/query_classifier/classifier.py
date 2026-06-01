"""
Query Classifier Service — LangChain LCEL
Tags a query with HR policy categories (16 categories defined in the prompt).

Chain: ChatPromptTemplate | ChatOllama | StrOutputParser | JSON extractor
"""
import os
from utils.llm_utils import load_prompt
from utils.chain_builder import build_json_chain

_DIR = os.path.dirname(__file__)
SYSTEM_PROMPT_PATH = os.path.join(_DIR, "../../prompts/query_classifier/system.txt")
HUMAN_PROMPT_PATH  = os.path.join(_DIR, "../../prompts/query_classifier/human.txt")


class QueryClassifier:
    """
    LangChain LCEL chain that classifies a query into HR policy categories.

    Chain:
        {query} → ChatPromptTemplate → ChatOllama(phi3) → StrOutputParser → JSON
    """

    def __init__(self):
        system = load_prompt(SYSTEM_PROMPT_PATH)
        human  = load_prompt(HUMAN_PROMPT_PATH)
        self._chain = build_json_chain(system, human)

    def classify(self, query: str) -> dict:
        """
        Invoke the classification chain.

        Returns:
            {"query": str, "categories": list[str],
             "primary_category": str, "confidence": float}
        """
        try:
            result = self._chain.invoke({"query": query})
            return {
                "query": query,
                "categories": result.get("categories", ["GENERAL"]),
                "primary_category": result.get("primary_category", "GENERAL"),
                "confidence": float(result.get("confidence", 0.5)),
            }
        except Exception:
            return {
                "query": query,
                "categories": ["GENERAL"],
                "primary_category": "GENERAL",
                "confidence": 0.5,
            }

