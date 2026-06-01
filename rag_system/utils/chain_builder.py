"""
LangChain LCEL Chain Builder.

Central factory for building reusable LangChain chains.
All services import from here to avoid duplicated chain setup.
"""
import json
import re
from typing import Any

from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

from utils.llm_utils import get_llm


# ── JSON extraction helper ────────────────────────────────────────────────────
def _extract_json(text: str) -> dict:
    """
    Safely extract a JSON object from LLM text that may contain
    surrounding prose or markdown fences.
    """
    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strip markdown fences
    cleaned = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Greedy match for first {...} block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    raise ValueError(f"No valid JSON found in LLM response:\n{text[:300]}")


_json_extractor = RunnableLambda(_extract_json)


def build_json_chain(system_template: str, human_template: str) -> Any:
    """
    Build an LCEL chain that:
      1. Formats ChatPromptTemplate from system + human templates
      2. Calls ChatOllama (phi3)
      3. Parses output as plain string
      4. Extracts JSON dict via regex-safe parser

    Returns a Runnable that accepts a dict of template variables
    and returns a parsed dict.

    Usage:
        chain = build_json_chain(system_txt, human_txt)
        result = chain.invoke({"query": "..."})
    """
    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(system_template),
        HumanMessagePromptTemplate.from_template(human_template),
    ])
    llm = get_llm()
    return prompt | llm | StrOutputParser() | _json_extractor


def build_text_chain(system_template: str, human_template: str, temperature: float = 0.1) -> Any:
    """
    Build an LCEL chain that returns raw string output.
    Used for the answer generator where we want free-form text.
    """
    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(system_template),
        HumanMessagePromptTemplate.from_template(human_template),
    ])
    llm = get_llm(temperature=temperature)
    return prompt | llm | StrOutputParser()
