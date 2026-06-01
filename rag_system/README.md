# HR Policy RAG System — Rikalp Capital
### Industrial-grade RAG · LangChain LCEL · phi3 · ChromaDB · BM25 · RRF

---

## LangChain Architecture

Every service is a **LangChain LCEL chain** composed with the `|` operator.

```
User Query
    │
    ▼
┌─────────────────────────────────────────────┐
│  QueryRouter  (LCEL Chain)                  │
│  ChatPromptTemplate | ChatOllama | JSON      │
│  → DIRECT / ENHANCED / DECOMPOSED /          │
│    CONVERSATIONAL                            │
└──────────────────┬──────────────────────────┘
                   │
    ┌──────────────▼──────────────┐
    │  QueryClassifier (LCEL)     │
    │  16 HR policy categories    │
    └──────────────┬──────────────┘
                   │
          ┌────────▼────────┐
          │ QueryEnhancer   │  ← LCEL chain (if ENHANCED route)
          │ (LCEL)          │
          └────────┬────────┘
                   │
          ┌────────▼────────────┐
          │ SubQueryGenerator   │  ← LCEL chain (if DECOMPOSED route)
          │ (LCEL)              │
          └────────┬────────────┘
                   │
┌──────────────────▼──────────────────────────┐
│          EnsembleRetriever                   │
│  ┌──────────────────┐  ┌──────────────────┐ │
│  │  Chroma (HNSW)   │  │   BM25Retriever  │ │
│  │  LangChain dense │  │  (BaseRetriever) │ │
│  │  retriever       │  │   Okapi sparse   │ │
│  └────────┬─────────┘  └────────┬─────────┘ │
│           └──────────┬──────────┘           │
│                ┌─────▼──────┐               │
│                │  RRF Fusion│ (weights 0.6/0.4)
│                └────────────┘               │
└─────────────────────────────────────────────┘
                   │
          ┌────────▼────────────┐
          │   LLMReranker       │  ← LCEL chain (optional toggle)
          │   (LCEL)            │
          └────────┬────────────┘
                   │
          ┌────────▼────────────┐
          │  AnswerGenerator    │  ← LCEL chain
          │  (LCEL)             │
          └─────────────────────┘
```

## LangChain Components Used

| Component | LangChain Class | Role |
|---|---|---|
| LLM | `ChatOllama` (langchain-ollama) | phi3 inference for all chains |
| Embeddings | `OllamaEmbeddings` | nomic-embed-text vectors |
| Vector Store | `Chroma` (langchain-chroma) | Persistent HNSW dense store |
| Dense Retriever | `Chroma.as_retriever()` | Semantic similarity search |
| Sparse Retriever | `BM25Retriever(BaseRetriever)` | BM25Okapi Langchain wrapper |
| Hybrid Retriever | `EnsembleRetriever` | RRF fusion of dense + sparse |
| Document Loader | `PyPDFLoader` | PDF ingestion |
| Text Splitter | `RecursiveCharacterTextSplitter` | Chunking |
| Prompt Templates | `ChatPromptTemplate` | System + Human message structuring |
| Output Parsers | `StrOutputParser` + custom JSON extractor | Structured LLM outputs |
| Chain Composition | LCEL `\|` operator | All service pipelines |

## Prerequisites

```bash
# 1. Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 2. Pull models
ollama pull phi3
ollama pull nomic-embed-text

# 3. Install Python dependencies
pip install -r requirements.txt
```

## Run

```bash
cd rag_system
streamlit run app.py
```

## Project Structure

```
rag_system/
├── app.py                                ← Streamlit UI
├── config.py                             ← All settings
├── requirements.txt
│
├── utils/
│   ├── llm_utils.py                      ← get_llm() / get_embeddings() factories
│   └── chain_builder.py                  ← build_json_chain() / build_text_chain()
│
├── vectordb/
│   └── store.py                          ← LangChain Chroma + OllamaEmbeddings
│
├── services/
│   ├── query_router/router.py            ← LCEL: route classification
│   ├── query_enhancer/enhancer.py        ← LCEL: query enrichment
│   ├── query_classifier/classifier.py   ← LCEL: category tagging
│   ├── subquery_generator/generator.py  ← LCEL: decomposition
│   ├── retrieval/bm25_retriever.py      ← LangChain BaseRetriever (BM25)
│   ├── reranker/rrf_reranker.py         ← Reciprocal Rank Fusion utility
│   ├── reranker/llm_reranker.py         ← LCEL: cross-encoder scoring
│   ├── answer_generator.py              ← LCEL: final synthesis
│   └── rag_pipeline.py                  ← EnsembleRetriever + full orchestration
│
└── prompts/
    ├── query_router/     system.txt + human.txt
    ├── query_enhancer/   system.txt + human.txt
    ├── query_classifier/ system.txt + human.txt
    ├── subquery_generator/ system.txt + human.txt
    └── reranker/         system.txt + human.txt
```

