"""
ChromaDB Vector Store — LangChain Integration

Uses:
  - langchain_chroma.Chroma          for vector store operations
  - langchain_ollama.OllamaEmbeddings for embedding
  - langchain.text_splitter.RecursiveCharacterTextSplitter for chunking
  - langchain_community.document_loaders.PyPDFLoader for PDF loading
"""
import os
from typing import List, Dict, Any, Callable, Optional

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from utils.llm_utils import get_embeddings
from config import (
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    DENSE_TOP_K,
)


class VectorStore:
    """
    Wraps LangChain's Chroma vector store with Ollama embeddings.
    Provides ingest, dense retrieval, and full corpus access for BM25.
    """

    def __init__(self):
        self._embeddings = get_embeddings()
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        # LangChain Chroma — persists to disk automatically
        self._store = Chroma(
            collection_name=CHROMA_COLLECTION_NAME,
            embedding_function=self._embeddings,
            persist_directory=CHROMA_PERSIST_DIR,
        )

    # ------------------------------------------------------------------ #
    #  INGESTION                                                           #
    # ------------------------------------------------------------------ #

    def ingest_pdf(
        self,
        pdf_path: str,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> int:
        """
        Load a PDF with PyPDFLoader, split with RecursiveCharacterTextSplitter,
        embed with OllamaEmbeddings, and upsert into Chroma.

        Returns the number of chunks stored.
        """
        # 1. Load
        loader = PyPDFLoader(pdf_path)
        pages: List[Document] = loader.load()

        # 2. Split
        chunks: List[Document] = self._splitter.split_documents(pages)

        # Enrich metadata
        source_name = os.path.basename(pdf_path)
        for i, chunk in enumerate(chunks):
            chunk.metadata["source"] = source_name
            chunk.metadata["chunk_index"] = str(i)

        # 3. Embed + store in batches (avoid OOM on large docs)
        batch_size = 10
        total = len(chunks)
        for i in range(0, total, batch_size):
            batch = chunks[i : i + batch_size]
            ids = [f"{source_name}_chunk_{i + j}" for j in range(len(batch))]
            self._store.add_documents(documents=batch, ids=ids)
            if progress_callback:
                progress_callback(min(i + batch_size, total), total)

        return total

    # ------------------------------------------------------------------ #
    #  DENSE RETRIEVAL                                                     #
    # ------------------------------------------------------------------ #

    def dense_retrieve(
        self, query: str, top_k: int = DENSE_TOP_K
    ) -> List[Dict[str, Any]]:
        """
        Semantic similarity search via Chroma's HNSW index.
        Returns a list of dicts with content, metadata, score.
        """
        safe_k = min(top_k, self.collection_count())
        if safe_k == 0:
            return []

        # similarity_search_with_relevance_scores returns (Document, score)
        results = self._store.similarity_search_with_relevance_scores(
            query=query, k=safe_k
        )
        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score),
                "retrieval_type": "dense",
            }
            for doc, score in results
        ]

    # ------------------------------------------------------------------ #
    #  BM25 CORPUS ACCESS                                                  #
    # ------------------------------------------------------------------ #

    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Return every stored chunk for BM25 index construction."""
        raw = self._store.get()          # {"ids": [...], "documents": [...], "metadatas": [...]}
        docs = []
        for text, meta in zip(raw.get("documents", []), raw.get("metadatas", [])):
            if text:
                docs.append({"content": text, "metadata": meta or {}})
        return docs

    # ------------------------------------------------------------------ #
    #  UTILITIES                                                           #
    # ------------------------------------------------------------------ #

    def collection_count(self) -> int:
        """Number of chunks currently in the collection."""
        return self._store._collection.count()

    def clear_collection(self):
        """Delete all documents from the collection."""
        self._store._collection.delete(
            where={"chunk_index": {"$gte": "0"}}   # delete all
        )
        # Re-initialise to be safe
        self._store = Chroma(
            collection_name=CHROMA_COLLECTION_NAME,
            embedding_function=self._embeddings,
            persist_directory=CHROMA_PERSIST_DIR,
        )

    @property
    def as_langchain_retriever(self):
        """
        Expose the underlying Chroma store as a LangChain BaseRetriever.
        Useful for plugging into LangChain chains directly.
        """
        return self._store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": DENSE_TOP_K},
        )

