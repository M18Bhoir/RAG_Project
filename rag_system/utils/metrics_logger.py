"""
Metrics Logger & Analytics Engine for HR Policy RAG System.
Handles logging of queries, latencies, routes, categories, and user feedback.
Provides analytics calculations for the UI.
"""
import os
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

_METRICS_DIR = Path(__file__).parent.parent / "logs"
_METRICS_FILE = _METRICS_DIR / "metrics.jsonl"


def _ensure_metrics_file():
    """Ensure logs directory and metrics file exist."""
    _METRICS_DIR.mkdir(exist_ok=True)
    if not _METRICS_FILE.exists():
        _METRICS_FILE.touch()


def log_query_metrics(
    query: str,
    route: str,
    primary_category: str,
    elapsed_time: float,
    retrieved_docs_count: int,
    dense_count: int,
    sparse_count: int,
    llm_rerank: bool,
) -> str:
    """
    Log query performance and routing metrics to the JSONL file.
    Returns the unique query_id generated for this interaction.
    """
    _ensure_metrics_file()
    query_id = str(uuid.uuid4())
    
    log_entry = {
        "query_id": query_id,
        "timestamp": datetime.utcnow().isoformat(),
        "query": query,
        "route": route,
        "primary_category": primary_category,
        "elapsed_time": elapsed_time,
        "retrieved_docs_count": retrieved_docs_count,
        "dense_count": dense_count,
        "sparse_count": sparse_count,
        "llm_rerank": llm_rerank,
        "feedback": None  # Will be populated later if user upvotes/downvotes
    }
    
    try:
        with open(_METRICS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")
    except Exception:
        pass
        
    return query_id


def update_query_feedback(query_id: str, feedback: str) -> bool:
    """
    Update the feedback field for an existing query log entry.
    feedback should be 'thumbs_up' or 'thumbs_down'.
    """
    _ensure_metrics_file()
    if not query_id:
        return False
        
    updated = False
    temp_entries = []
    
    try:
        if not _METRICS_FILE.exists():
            return False
            
        with open(_METRICS_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                    if entry.get("query_id") == query_id:
                        entry["feedback"] = feedback
                        updated = True
                    temp_entries.append(entry)
                except json.JSONDecodeError:
                    continue
                    
        if updated:
            with open(_METRICS_FILE, "w", encoding="utf-8") as f:
                for entry in temp_entries:
                    f.write(json.dumps(entry) + "\n")
    except Exception:
        return False
        
    return updated


def get_analytics() -> Dict[str, Any]:
    """
    Read metrics.jsonl and calculate operational and business impact statistics.
    """
    _ensure_metrics_file()
    
    total_queries = 0
    total_latency = 0.0
    
    # Route distribution counts
    routes = {}
    # Category counts
    categories = {}
    
    # Feedback counts
    thumbs_up = 0
    thumbs_down = 0
    
    # Ingestion or retrieval configurations saved metrics
    fused_retrieval_count = 0
    llm_rerank_count = 0
    
    try:
        if _METRICS_FILE.exists():
            with open(_METRICS_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        entry = json.loads(line)
                        total_queries += 1
                        total_latency += entry.get("elapsed_time", 0.0)
                        
                        r = entry.get("route", "UNKNOWN")
                        routes[r] = routes.get(r, 0) + 1
                        
                        c = entry.get("primary_category", "UNKNOWN")
                        categories[c] = categories.get(c, 0) + 1
                        
                        feedback = entry.get("feedback")
                        if feedback == "thumbs_up":
                            thumbs_up += 1
                        elif feedback == "thumbs_down":
                            thumbs_down += 1
                            
                        if entry.get("dense_count", 0) > 0 or entry.get("sparse_count", 0) > 0:
                            fused_retrieval_count += 1
                        if entry.get("llm_rerank"):
                            llm_rerank_count += 1
                    except json.JSONDecodeError:
                        continue
    except Exception:
        pass

    avg_latency = (total_latency / total_queries) if total_queries > 0 else 0.0
    
    # Short circuit rate: percentage of queries routed to CONVERSATIONAL
    conversational_count = routes.get("CONVERSATIONAL", 0)
    short_circuit_rate = (conversational_count / total_queries * 100) if total_queries > 0 else 0.0
    
    # Positive feedback rate
    total_feedback = thumbs_up + thumbs_down
    positive_feedback_rate = (thumbs_up / total_feedback * 100) if total_feedback > 0 else 0.0
    
    # Format and return analytics dict
    return {
        "total_queries": total_queries,
        "avg_latency": avg_latency,
        "routes": routes,
        "categories": categories,
        "thumbs_up": thumbs_up,
        "thumbs_down": thumbs_down,
        "total_feedback": total_feedback,
        "positive_feedback_rate": positive_feedback_rate,
        "short_circuit_rate": short_circuit_rate,
        "fused_retrieval_count": fused_retrieval_count,
        "llm_rerank_count": llm_rerank_count
    }
