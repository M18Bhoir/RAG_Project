import streamlit as st

from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# =========================
# UI
# =========================
st.set_page_config(page_title="RAG Q&A App", layout="wide")

st.title("📚 RAG Q&A with Your Own Text")
st.write("Paste any paragraph and ask questions based on it.")

# Input text
input_text = st.text_area("Enter your paragraph:", height=200)

# User question
query = st.text_input("Ask a question:")

# Button
run_button = st.button("Get Answer")

# =========================
# Run RAG Pipeline
# =========================
if run_button and input_text and query:

    # Step 1: Convert to Document
    docs = [Document(page_content=input_text)]

    # Step 2: Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50
    )
    split_docs = text_splitter.split_documents(docs)

    # Step 3: Embeddings
    embedding = OllamaEmbeddings(model="nomic-embed-text")

    # Step 4: Vector Store
    vectorstore = Chroma.from_documents(
        documents=split_docs,
        embedding=embedding
    )

    # Step 5: Retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    )

    # Debug retrieval (optional UI)
    with st.expander("🔍 Retrieved Chunks"):
        retrieved_docs = retriever.invoke(query)
        for i, d in enumerate(retrieved_docs):
            st.write(f"Chunk {i+1}:")
            st.info(d.page_content)

    # Step 6: Prompt
    prompt = ChatPromptTemplate.from_template("""
    Answer the question based only on the context below.

    Context:
    {context}

    Question:
    {question}
    """)

    # Step 7: LLM
    llm = OllamaLLM(model="phi3")

    # Step 8: Formatter
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # Step 9: RAG Chain
    rag_chain = (
        {
            "context": lambda x: format_docs(retriever.invoke(x["question"])),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    # Step 10: Get Answer
    response = rag_chain.invoke({"question": query})

    # Output
    st.subheader("💡 Answer")
    st.success(response)

elif run_button:
    st.warning("Please enter both text and a question.")