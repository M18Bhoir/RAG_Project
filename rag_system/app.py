"""
HR Policy RAG System — Streamlit UI
Powered by: phi3 (Ollama) + ChromaDB + BM25 + RRF + LLM Reranker
"""
import os
import sys
import time
import tempfile

import streamlit as st

# ── path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from services.rag_pipeline import RAGPipeline
from vectordb.store import VectorStore
from config import LLM_MODEL, EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, FINAL_TOP_K

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HR Policy RAG — Rikalp Capital",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main-header {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    padding: 2rem 2rem 1.5rem 2rem;
    border-radius: 12px;
    margin-bottom: 1.5rem;
    color: white;
  }
  .main-header h1 { margin: 0; font-size: 1.8rem; }
  .main-header p  { margin: 0.3rem 0 0 0; opacity: 0.75; font-size: 0.9rem; }

  .trace-box {
    background: #0e1117;
    border: 1px solid #333;
    border-radius: 8px;
    padding: 1rem;
    font-family: monospace;
    font-size: 0.8rem;
    color: #cdd6f4;
    white-space: pre-wrap;
  }
  .chunk-card {
    background: #1e1e2e;
    border-left: 3px solid #89b4fa;
    border-radius: 6px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.6rem;
    font-size: 0.83rem;
    color: #cdd6f4;
  }
  .chunk-card.bm25  { border-left-color: #a6e3a1; }
  .chunk-card.both  { border-left-color: #fab387; }
  .tag {
    display: inline-block;
    font-size: 0.7rem;
    padding: 1px 6px;
    border-radius: 4px;
    margin-right: 4px;
    font-weight: 600;
  }
  .tag-dense  { background: #1e3a5f; color: #89b4fa; }
  .tag-bm25   { background: #1a3a1a; color: #a6e3a1; }
  .tag-both   { background: #3a2a0a; color: #fab387; }
  .tag-route  { background: #2d1b69; color: #cba6f7; }
  .tag-cat    { background: #1a2a3a; color: #89dceb; }
  .stChatMessage { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pipeline" not in st.session_state:
    st.session_state.pipeline = RAGPipeline()
if "last_trace" not in st.session_state:
    st.session_state.last_trace = None
if "last_docs" not in st.session_state:
    st.session_state.last_docs = []
if "use_llm_reranker" not in st.session_state:
    st.session_state.use_llm_reranker = True


# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_resource
def get_vector_store():
    return VectorStore()


def format_route_badge(route: str) -> str:
    colors = {
        "DIRECT": "🟢",
        "ENHANCED": "🟡",
        "DECOMPOSED": "🔴",
        "CONVERSATIONAL": "🔵",
    }
    return f"{colors.get(route, '⚪')} **{route}**"


def render_chunk_card(doc: dict, rank: int):
    sources = doc.get("sources", [doc.get("retrieval_type", "?")])
    tag_class = "both" if len(sources) > 1 else ("bm25" if "bm25" in sources else "dense")
    source_tags = "".join(
        f'<span class="tag tag-{s}">{s.upper()}</span>' for s in sources
    )
    meta = doc.get("metadata", {})
    llm_score = doc.get("llm_score", "—")
    rrf_score = doc.get("rrf_score", "—")
    llm_score_str = f"{llm_score:.1f}/10" if isinstance(llm_score, float) else llm_score
    rrf_score_str = f"{rrf_score:.4f}" if isinstance(rrf_score, float) else rrf_score

    content_preview = doc["content"][:350].replace("<", "&lt;").replace(">", "&gt;")
    if len(doc["content"]) > 350:
        content_preview += "…"

    st.markdown(f"""
<div class="chunk-card {tag_class}">
  <div style="margin-bottom:0.4rem;">
    <strong>#{rank}</strong> &nbsp;|&nbsp; Page {meta.get('page','?')} &nbsp;|&nbsp;
    {source_tags}
    <span style="float:right; opacity:0.6; font-size:0.75rem;">
      RRF: {rrf_score_str} &nbsp;|&nbsp; LLM: {llm_score_str}
    </span>
  </div>
  <div>{content_preview}</div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    # ── Document Ingestion ────────────────────────────────────────────────────
    st.markdown("### 📁 Document Ingestion")

    vs = get_vector_store()
    doc_count = vs.collection_count()
    st.metric("Chunks in DB", doc_count)

    uploaded_file = st.file_uploader(
        "Upload PDF to Vector DB",
        type=["pdf"],
        help="PDF will be chunked with RecursiveTextSplitter and embedded via Ollama.",
    )

    col1, col2 = st.columns(2)
    with col1:
        ingest_btn = st.button("➕ Ingest PDF", use_container_width=True, type="primary")
    with col2:
        clear_btn = st.button("🗑️ Clear DB", use_container_width=True)

    if clear_btn:
        vs.clear_collection()
        st.success("Vector DB cleared!")
        st.rerun()

    if ingest_btn:
        if uploaded_file is None:
            st.error("Please upload a PDF first.")
        else:
            with st.spinner("Ingesting document..."):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                progress_bar = st.progress(0, text="Embedding chunks...")

                def progress_cb(done, total):
                    pct = int(done / total * 100)
                    progress_bar.progress(pct, text=f"Embedding chunk {done}/{total}...")

                try:
                    chunk_count = vs.ingest_pdf(tmp_path, progress_callback=progress_cb)
                    progress_bar.empty()
                    st.success(f"✅ Ingested **{chunk_count}** chunks from `{uploaded_file.name}`")
                    st.rerun()
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")
                finally:
                    os.unlink(tmp_path)

    st.divider()

    # ── Pipeline Settings ─────────────────────────────────────────────────────
    st.markdown("### 🔧 Pipeline Options")

    st.session_state.use_llm_reranker = st.toggle(
        "LLM Reranker (phi3)",
        value=st.session_state.use_llm_reranker,
        help="Second-pass reranking using phi3. Slower but more accurate.",
    )

    st.markdown(f"""
**Model:** `{LLM_MODEL}`
**Embeddings:** `{EMBEDDING_MODEL}`
**Chunk size:** `{CHUNK_SIZE}` / overlap `{CHUNK_OVERLAP}`
**Final top-k:** `{FINAL_TOP_K}`
""")

    st.divider()

    # ── Clear chat ────────────────────────────────────────────────────────────
    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_trace = None
        st.session_state.last_docs = []
        st.rerun()

    st.markdown("---")
    st.caption("Rikalp Capital HR Policy Assistant\nPowered by phi3 · Ollama · ChromaDB")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN LAYOUT
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="main-header">
  <h1>📋 HR Policy RAG Assistant</h1>
  <p>Rikalp Capital Private Limited · phi3 + Ollama + ChromaDB + BM25 + RRF Reranker</p>
</div>
""", unsafe_allow_html=True)

# Two-column layout: Chat | Debug panel
chat_col, debug_col = st.columns([3, 2])

# ── CHAT COLUMN ───────────────────────────────────────────────────────────────
with chat_col:
    st.markdown("### 💬 Chat")

    # Render history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Input
    user_input = st.chat_input("Ask about HR policies, leave, attendance, travel…")

    if user_input:
        if vs.collection_count() == 0:
            st.warning("⚠️ No documents in the vector DB. Please upload and ingest a PDF first.")
        else:
            # Append user message
            st.session_state.messages.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)

            # Run pipeline
            with st.chat_message("assistant"):
                status_placeholder = st.empty()
                answer_placeholder = st.empty()

                status_log = []

                def update_status(msg: str):
                    status_log.append(msg)
                    status_placeholder.markdown(
                        "```\n" + "\n".join(status_log[-5:]) + "\n```"
                    )

                try:
                    start = time.time()
                    result = st.session_state.pipeline.run(
                        query=user_input,
                        use_llm_reranker=st.session_state.use_llm_reranker,
                        status_callback=update_status,
                    )
                    elapsed = time.time() - start

                    status_placeholder.empty()
                    answer = result["answer"]
                    answer_placeholder.markdown(answer)

                    # Store trace + docs
                    st.session_state.last_trace = result["pipeline_trace"]
                    st.session_state.last_docs = result["retrieved_docs"]
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer}
                    )

                    st.caption(f"⏱️ {elapsed:.1f}s · {len(result['retrieved_docs'])} context chunks")

                except Exception as e:
                    status_placeholder.empty()
                    err_msg = f"❌ Pipeline error: {str(e)}"
                    answer_placeholder.error(err_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": err_msg}
                    )


# ── DEBUG PANEL ───────────────────────────────────────────────────────────────
with debug_col:
    st.markdown("### 🔍 Pipeline Debug")

    if st.session_state.last_trace is None:
        st.info("Ask a question to see the pipeline trace here.")
    else:
        trace = st.session_state.last_trace
        docs = st.session_state.last_docs

        # Route badge
        route_info = trace.get("route", {})
        route = route_info.get("route", "—")
        reason = route_info.get("reason", "")
        st.markdown(f"**Route:** {format_route_badge(route)}")
        if reason:
            st.caption(f"↳ {reason}")

        # Classification
        cls = trace.get("classification", {})
        if cls:
            cats = cls.get("categories", [])
            primary = cls.get("primary_category", "")
            conf = cls.get("confidence", 0)
            st.markdown(f"**Category:** `{primary}` ({conf*100:.0f}% conf)")
            if len(cats) > 1:
                st.caption("Also: " + ", ".join(c for c in cats if c != primary))

        # Enhancement
        enh = trace.get("enhancement")
        if enh:
            with st.expander("✨ Enhanced Query"):
                st.markdown(f"**Original:** {enh.get('original_query','')}")
                st.markdown(f"**Enhanced:** {enh.get('enhanced_query','')}")
                kws = enh.get("keywords", [])
                if kws:
                    st.markdown("**Keywords:** " + " · ".join(f"`{k}`" for k in kws))

        # Sub-queries
        sq = trace.get("sub_queries")
        if sq and sq.get("sub_queries"):
            with st.expander(f"🔪 Sub-queries ({len(sq['sub_queries'])})"):
                for i, q in enumerate(sq["sub_queries"], 1):
                    st.markdown(f"**{i}.** {q}")

        # Retrieval stats
        ret = trace.get("retrieval")
        if ret:
            c1, c2, c3 = st.columns(3)
            c1.metric("Dense", ret.get("dense_count", 0))
            c2.metric("BM25", ret.get("sparse_count", 0))
            c3.metric("Fused", ret.get("fused_count", 0))

        st.markdown(f"**After merge:** `{trace.get('candidates_after_merge','—')}` · "
                    f"**LLM rerank:** {'✅' if trace.get('llm_reranking') else '❌'} · "
                    f"**Final:** `{trace.get('final_doc_count','—')}`")

        st.divider()

        # Retrieved chunks
        st.markdown(f"#### 📄 Context Chunks ({len(docs)})")
        if docs:
            for i, doc in enumerate(docs, 1):
                render_chunk_card(doc, i)
        else:
            st.caption("No chunks retrieved.")
