"""
RAG Pipeline Orchestrator — LangChain LCEL

Full pipeline using LangChain primitives:
  - EnsembleRetriever   : fuses dense (Chroma) + sparse (BM25) with RRF weights
  - LCEL chains         : all service stages are LangChain runnables
  - RunnablePassthrough : for transparent trace propagation

Flow:
  Query
    → QueryRouter (LCEL chain)
    → QueryClassifier (LCEL chain)
    → [optional] QueryEnhancer (LCEL chain)
    → [optional] SubQueryGenerator (LCEL chain)
    → EnsembleRetriever (dense + BM25 with RRF)
    → [optional] LLMReranker (LCEL chain)
    → AnswerGenerator (LCEL chain)
"""
from typing import Dict, Any, List, Callable, Optional

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun

from services.query_router.router import QueryRouter
from services.query_enhancer.enhancer import QueryEnhancer
from services.query_classifier.classifier import QueryClassifier
from services.subquery_generator.generator import SubQueryGenerator
from services.retrieval.bm25_retriever import BM25Retriever
from services.reranker.rrf_reranker import rrf_rerank
from services.reranker.llm_reranker import LLMReranker
from services.answer_generator import AnswerGenerator
from vectordb.store import VectorStore
from config import DENSE_TOP_K, BM25_TOP_K, FINAL_TOP_K


class EnsembleRetriever(BaseRetriever):
    """
    Custom EnsembleRetriever that combines multiple retrievers with weighted RRF.
    """
    retrievers: List[BaseRetriever]
    weights: List[float]

    class Config:
        arbitrary_types_allowed = True

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun, **kwargs: Any
    ) -> List[Document]:
        """Retrieve documents using ensemble of retrievers with RRF."""
        # Normalize weights
        total_weight = sum(self.weights)
        normalized_weights = [w / total_weight for w in self.weights]

        # Get results from each retriever
        all_results = {}
        for i, retriever in enumerate(self.retrievers):
            docs = retriever.invoke(query)
            for rank, doc in enumerate(docs):
                doc_id = doc.page_content[:100]  # Use content start as identifier
                if doc_id not in all_results:
                    all_results[doc_id] = {"doc": doc, "score": 0}
                # RRF: 1 / (k + rank) with weight
                all_results[doc_id]["score"] += normalized_weights[i] / (60 + rank + 1)

        # Sort by score and return
        sorted_results = sorted(
            all_results.values(), key=lambda x: x["score"], reverse=True
        )
        return [result["doc"] for result in sorted_results]


def _doc_to_dict(doc: Document, retrieval_type: str = "dense") -> dict:
    """Convert a LangChain Document to the internal dict format."""
    return {
        "content": doc.page_content,
        "metadata": doc.metadata,
        "score": doc.metadata.get("relevance_score", doc.metadata.get("bm25_score", 0.0)),
        "retrieval_type": retrieval_type,
    }


class RAGPipeline:
    """
    Orchestrates all LangChain services into a single callable pipeline.

    Key LangChain components used:
      • ChatOllama           — phi3 LLM (via all service chains)
      • OllamaEmbeddings     — via VectorStore / Chroma
      • Chroma               — persistent dense vector store
      • EnsembleRetriever    — combines Chroma + BM25 with configurable weights
      • ChatPromptTemplate   — structured prompt construction in every service
      • LCEL (|) chains      — Router, Enhancer, Classifier, SubQuery, Reranker, Generator
    """

    def __init__(self):
        # ── LangChain services (each is an LCEL chain internally) ────────
        self.vector_store  = VectorStore()
        self.router        = QueryRouter()
        self.enhancer      = QueryEnhancer()
        self.classifier    = QueryClassifier()
        self.subquery_gen  = SubQueryGenerator()
        self.bm25_retriever = BM25Retriever()
        self.llm_reranker  = LLMReranker()
        self.answer_gen    = AnswerGenerator()

    # ------------------------------------------------------------------ #
    #  EnsembleRetriever Construction                                      #
    # ------------------------------------------------------------------ #

    def _build_ensemble_retriever(self) -> EnsembleRetriever:
        """
        Build a LangChain EnsembleRetriever that fuses:
          - Chroma HNSW dense retriever  (weight = 0.6)
          - BM25 sparse retriever        (weight = 0.4)

        EnsembleRetriever internally uses Reciprocal Rank Fusion (RRF)
        to merge ranked lists from both retrievers.
        """
        # 1. Rebuild BM25 index from the current ChromaDB corpus
        all_docs = self.vector_store.get_all_documents()
        self.bm25_retriever.build_index(all_docs)
        self.bm25_retriever.top_k = BM25_TOP_K

        # 2. LangChain Chroma retriever
        dense_retriever = self.vector_store.as_langchain_retriever

        # 3. EnsembleRetriever — RRF fusion happens here
        ensemble = EnsembleRetriever(
            retrievers=[dense_retriever, self.bm25_retriever],
            weights=[0.6, 0.4],
        )
        return ensemble

    # ------------------------------------------------------------------ #
    #  Retrieval for a single query                                        #
    # ------------------------------------------------------------------ #

    def _retrieve(
        self,
        query: str,
        ensemble: EnsembleRetriever,
    ) -> Dict[str, Any]:
        """
        Run the EnsembleRetriever for one query.
        Also runs individual retrievers separately so we can log counts.
        """
        # EnsembleRetriever.invoke() returns deduplicated + RRF-fused Documents
        fused_docs: List[Document] = ensemble.invoke(query)

        # Separate retrievers for debug counts
        dense_docs  = self.vector_store.dense_retrieve(query, top_k=DENSE_TOP_K)
        sparse_docs = self.bm25_retriever.retrieve_as_dicts(query, top_k=BM25_TOP_K)

        fused = [_doc_to_dict(d) for d in fused_docs]

        return {
            "fused": fused,
            "dense_count": len(dense_docs),
            "sparse_count": len(sparse_docs),
            "fused_count": len(fused),
        }

    # ------------------------------------------------------------------ #
    #  Deduplication across multiple sub-query result sets                 #
    # ------------------------------------------------------------------ #

    def _merge_and_deduplicate(self, lists: List[List[dict]]) -> List[dict]:
        seen, merged = set(), []
        for doc_list in lists:
            for doc in doc_list:
                fp = doc["content"][:120].strip()
                if fp not in seen:
                    seen.add(fp)
                    merged.append(doc)
        return merged

    # ------------------------------------------------------------------ #
    #  MAIN PIPELINE RUN                                                   #
    # ------------------------------------------------------------------ #

    def run(
        self,
        query: str,
        use_llm_reranker: bool = True,
        status_callback: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Execute the full RAG pipeline.

        LangChain components invoked in order:
          1. QueryRouter       (LCEL: ChatPromptTemplate | ChatOllama | JSON)
          2. QueryClassifier   (LCEL: ChatPromptTemplate | ChatOllama | JSON)
          3. QueryEnhancer     (LCEL: ChatPromptTemplate | ChatOllama | JSON) [if ENHANCED]
          4. SubQueryGenerator (LCEL: ChatPromptTemplate | ChatOllama | JSON) [if DECOMPOSED]
          5. EnsembleRetriever (Chroma dense + BM25 sparse, RRF fusion)
          6. LLMReranker       (LCEL: ChatPromptTemplate | ChatOllama | JSON) [if enabled]
          7. AnswerGenerator   (LCEL: ChatPromptTemplate | ChatOllama | StrOutput)

        Returns:
            {
                "answer": str,
                "pipeline_trace": dict,   ← full debug info per stage
                "retrieved_docs": list    ← final context docs with scores
            }
        """

        def _s(msg: str):
            if status_callback:
                status_callback(msg)

        trace = {"original_query": query}

        # ── 1. ROUTE ──────────────────────────────────────────────────────
        _s("🔀 Routing query...")
        route_result = self.router.route(query)
        trace["route"] = route_result
        route = route_result["route"]

        # ── 2. CLASSIFY ───────────────────────────────────────────────────
        _s("🏷️ Classifying query...")
        trace["classification"] = self.classifier.classify(query)

        # ── 3. CONVERSATIONAL SHORT-CIRCUIT ───────────────────────────────
        if route == "CONVERSATIONAL":
            _s("💬 Conversational query — skipping retrieval.")
            return {
                "answer": (
                    "Hello! I'm the Rikalp Capital HR Policy Assistant. "
                    "Ask me anything about leave policy, attendance, salary, "
                    "dress code, travel reimbursement, grievances, and more."
                ),
                "pipeline_trace": trace,
                "retrieved_docs": [],
            }

        # ── 4. QUERY ENHANCEMENT ──────────────────────────────────────────
        active_query = query
        if route == "ENHANCED":
            _s("✨ Enhancing query...")
            enh = self.enhancer.enhance(query)
            active_query = enh["enhanced_query"]
            trace["enhancement"] = enh
        else:
            trace["enhancement"] = None

        # ── 5. BUILD EnsembleRetriever (Chroma + BM25 + RRF) ─────────────
        _s("📚 Building EnsembleRetriever (dense + BM25)...")
        ensemble = self._build_ensemble_retriever()

        # ── 6. RETRIEVAL ──────────────────────────────────────────────────
        all_fused: List[List[dict]] = []

        if route == "DECOMPOSED":
            _s("🔪 Decomposing into sub-queries...")
            sq_result = self.subquery_gen.generate(active_query)
            trace["sub_queries"] = sq_result

            for i, sq in enumerate(sq_result["sub_queries"]):
                _s(f"🔍 EnsembleRetriever — sub-query {i+1}/{len(sq_result['sub_queries'])}...")
                ret = self._retrieve(sq, ensemble)
                all_fused.append(ret["fused"])
                trace[f"sub_query_{i+1}_retrieval"] = {
                    "query": sq,
                    "dense_count": ret["dense_count"],
                    "sparse_count": ret["sparse_count"],
                    "fused_count": ret["fused_count"],
                }
        else:
            trace["sub_queries"] = None
            _s("🔍 Running EnsembleRetriever (dense + BM25 + RRF)...")
            ret = self._retrieve(active_query, ensemble)
            all_fused.append(ret["fused"])
            trace["retrieval"] = {
                "dense_count": ret["dense_count"],
                "sparse_count": ret["sparse_count"],
                "fused_count": ret["fused_count"],
            }

        # ── 7. MERGE + DEDUPLICATE ────────────────────────────────────────
        candidates = self._merge_and_deduplicate(all_fused)
        trace["candidates_after_merge"] = len(candidates)

        # ── 8. LLM RERANKER ───────────────────────────────────────────────
        if use_llm_reranker and candidates:
            _s("🧠 LLM reranking with phi3...")
            final_docs = self.llm_reranker.rerank(active_query, candidates, top_k=FINAL_TOP_K)
            trace["llm_reranking"] = True
        else:
            final_docs = candidates[:FINAL_TOP_K]
            trace["llm_reranking"] = False

        trace["final_doc_count"] = len(final_docs)

        # ── 9. ANSWER GENERATION ──────────────────────────────────────────
        _s("💡 Generating answer with phi3...")
        answer = self.answer_gen.generate(active_query, final_docs)

        return {
            "answer": answer,
            "pipeline_trace": trace,
            "retrieved_docs": final_docs,
        }

