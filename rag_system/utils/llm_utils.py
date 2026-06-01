"""
LangChain LLM + Embeddings factory.

Provides:
  - get_llm()        → LangChain ChatOllama (phi3)
  - get_embeddings() → LangChain OllamaEmbeddings
  - load_prompt()    → read prompt text from file
"""
import os
from functools import lru_cache

from langchain_ollama import ChatOllama, OllamaEmbeddings

from config import OLLAMA_BASE_URL, LLM_MODEL, EMBEDDING_MODEL, LLM_TEMPERATURE


def load_prompt(path: str) -> str:
    """Read a prompt template from disk."""
    abs_path = os.path.abspath(path)
    with open(abs_path, "r") as f:
        return f.read()


@lru_cache(maxsize=1)
def get_llm(temperature: float = LLM_TEMPERATURE) -> ChatOllama:
    """Return a cached ChatOllama instance for phi3."""
    return ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
    )


@lru_cache(maxsize=1)
def get_embeddings() -> OllamaEmbeddings:
    """Return a cached OllamaEmbeddings instance."""
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL,
    )
