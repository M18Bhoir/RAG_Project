"""
Central configuration for the RAG system.

Priority order (highest → lowest):
  1. Environment variables  (set in shell or loaded from .env)
  2. settings.yaml          (structured defaults)
  3. Hard-coded fallbacks   (last resort, keeps app running without any files)

Usage anywhere in the codebase:
    from config import OLLAMA_BASE_URL, LLM_MODEL, ...
"""
import os
import logging
import logging.config
from pathlib import Path

import yaml
from dotenv import load_dotenv

# ── Resolve project root (same dir as this file) ──────────────────────────
_ROOT = Path(__file__).parent

# ── 1. Load .env into os.environ (won't overwrite existing env vars) ──────
_env_file = _ROOT / ".env"
if _env_file.exists():
    load_dotenv(dotenv_path=_env_file, override=False)

# ── 2. Load settings.yaml ─────────────────────────────────────────────────
_yaml_file = _ROOT / "settings.yaml"
_yaml: dict = {}
if _yaml_file.exists():
    with open(_yaml_file, "r") as f:
        _yaml = yaml.safe_load(f) or {}


def _get(env_key: str, yaml_path: str, fallback):
    """
    Resolve a config value using the priority chain:
      env var → settings.yaml → fallback
    yaml_path uses dot-notation, e.g. "ollama.base_url"
    """
    # 1. Environment variable
    val = os.environ.get(env_key)
    if val is not None:
        # Cast to the same type as fallback
        try:
            if isinstance(fallback, bool):
                return val.lower() in ("true", "1", "yes")
            return type(fallback)(val)
        except (ValueError, TypeError):
            return val

    # 2. settings.yaml (dot-notation traversal)
    node = _yaml
    for key in yaml_path.split("."):
        if isinstance(node, dict):
            node = node.get(key)
        else:
            node = None
            break
    if node is not None:
        return node

    # 3. Hard-coded fallback
    return fallback


# ── Ollama ─────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL  = _get("OLLAMA_BASE_URL",  "ollama.base_url",       "http://localhost:11434")
LLM_MODEL        = _get("LLM_MODEL",        "ollama.llm_model",      "phi3")
EMBEDDING_MODEL  = _get("EMBEDDING_MODEL",  "ollama.embedding_model","nomic-embed-text")

# ── ChromaDB ───────────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR     = _get("CHROMA_PERSIST_DIR",     "chroma.persist_dir",      "./chroma_db")
CHROMA_COLLECTION_NAME = _get("CHROMA_COLLECTION_NAME", "chroma.collection_name",  "hr_policy_docs")

# ── Text Splitting ─────────────────────────────────────────────────────────
CHUNK_SIZE    = _get("CHUNK_SIZE",    "ingestion.chunk_size",    600)
CHUNK_OVERLAP = _get("CHUNK_OVERLAP", "ingestion.chunk_overlap", 100)

# ── Retrieval ──────────────────────────────────────────────────────────────
DENSE_TOP_K  = _get("DENSE_TOP_K",  "retrieval.dense_top_k",  10)
BM25_TOP_K   = _get("BM25_TOP_K",   "retrieval.bm25_top_k",   10)
FINAL_TOP_K  = _get("FINAL_TOP_K",  "retrieval.final_top_k",  5)
RRF_K        = _get("RRF_K",        "retrieval.rrf_k",         60)

# ── LLM Behaviour ──────────────────────────────────────────────────────────
LLM_TEMPERATURE    = _get("LLM_TEMPERATURE",    "llm.temperature",        0.0)
ANSWER_TEMPERATURE = _get("ANSWER_TEMPERATURE", "llm.answer_temperature", 0.1)
MAX_SUB_QUERIES    = _get("MAX_SUB_QUERIES",    "llm.max_sub_queries",    3)

# ── App meta ───────────────────────────────────────────────────────────────
APP_ENV   = _get("APP_ENV",   "app.env",       "development")
LOG_LEVEL = _get("LOG_LEVEL", "app.log_level", "INFO")

# ── Logging setup ──────────────────────────────────────────────────────────
_log_config_file = _ROOT / "logging.yaml"
if _log_config_file.exists():
    # Ensure log directory exists before dictConfig tries to open the file handler
    # Ensure log directories exist under project root and current working directory
    _log_dir = _ROOT / "logs"
    _log_dir.mkdir(exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    with open(_log_config_file, "r") as f:
        _log_cfg = yaml.safe_load(f)
    
    # Resolve relative log filenames to absolute paths relative to project root (handling backslashes)
    for handler in _log_cfg.get("handlers", {}).values():
        if "filename" in handler:
            filename = handler["filename"]
            normalized = filename.replace("\\", "/")
            if normalized.startswith("./logs/") or normalized.startswith("logs/"):
                base_name = normalized.split("logs/")[-1]
                handler["filename"] = str(_log_dir / base_name)

    # Apply LOG_LEVEL override from env/.env to the root logger
    _log_cfg.setdefault("root", {})["level"] = LOG_LEVEL
    logging.config.dictConfig(_log_cfg)
else:
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

