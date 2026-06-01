"""
Answer Generator Service — LangChain LCEL
Synthesises a final answer from reranked context chunks using phi3.

Chain: ChatPromptTemplate | ChatOllama | StrOutputParser
"""
from typing import List, Dict, Any

from utils.chain_builder import build_text_chain
from config import ANSWER_TEMPERATURE

# ── Prompts (inline — no file needed for the generator) ──────────────────────
_SYSTEM = """You are a helpful HR Policy Assistant for Rikalp Capital Private Limited.

Answer employee questions accurately and clearly using ONLY the provided context
from the company's HR Policy document.

Rules:
- Base your answer exclusively on the context provided.
- If the context lacks sufficient information say:
  "I couldn't find specific information about this in the HR Policy document."
- Be concise, structured, and professional.
- Use bullet points or numbered lists when listing rules, steps, or multiple items.
- Cite the relevant section/page where appropriate.
- Do NOT hallucinate or invent policy details.
"""

_HUMAN = """## Context
{context}

## Employee Question
{question}

## Answer"""


class AnswerGenerator:
    """
    LangChain LCEL chain that synthesises a final answer.

    Chain:
        {context, question} → ChatPromptTemplate → ChatOllama(phi3) → StrOutputParser
    """

    def __init__(self):
        self._chain = build_text_chain(_SYSTEM, _HUMAN, temperature=ANSWER_TEMPERATURE)

    def generate(self, query: str, context_docs: List[Dict[str, Any]]) -> str:
        """
        Build a context block from retrieved docs and invoke the answer chain.
        """
        if not context_docs:
            return (
                "I couldn't find relevant information in the HR Policy document "
                "to answer your question."
            )

        # Format context with source attribution
        context_parts = []
        for i, doc in enumerate(context_docs, 1):
            meta = doc.get("metadata", {})
            header = (
                f"[Chunk {i} | Page {meta.get('page', '?')} "
                f"| {meta.get('source', 'HR Policy')}]"
            )
            context_parts.append(f"{header}\n{doc['content']}")

        context = "\n\n---\n\n".join(context_parts)

        return self._chain.invoke({"context": context, "question": query})

