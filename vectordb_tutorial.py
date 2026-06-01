from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.vectorstores import Chroma

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# =========================
# Step 1: Input Corpus
# =========================
input_corpus = """Mumbai (Marathi: Mumbaī), formerly known as Bombay until 1995, is the capital of the Indian state of Maharashtra. It is India’s financial capital and the most populous city, with an estimated population of about 12.5 million. The larger Mumbai Metropolitan Region has over 23 million people, making it one of the world’s most populous urban areas. Located on the Konkan coast along the Arabian Sea, Mumbai has a deep natural harbour and is classified as an alpha global city.

Originally made up of seven islands, the area was inhabited by Marathi-speaking Koli communities. Over time, it came under various rulers, including the Portuguese and later the British, who received it in 1661 as part of a royal dowry. The Hornby Vellard project (1782–1845) joined the islands through land reclamation, transforming Mumbai into a major seaport and driving its growth in trade, infrastructure, and education. The city played an important role in India’s independence movement and became part of Maharashtra state in 1960.

Today, Mumbai is India’s leading financial, commercial, and entertainment hub. It hosts major institutions like the Bombay Stock Exchange and contributes significantly to the country’s GDP, industrial output, and maritime trade. The city is also home to key scientific institutions and the Hindi and Marathi film industries, including Bollywood—one of the largest film industries in the world. Its economic opportunities continue to attract migrants from across India."""

docs = [Document(page_content=input_corpus)]

# =========================
# Step 2: Chunking
# =========================
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

split_docs = text_splitter.split_documents(docs)

print("\n===== CHUNKS CREATED =====\n")
for i, doc in enumerate(split_docs):
    print(f"Chunk {i+1}:\n{doc.page_content}\n{'-'*50}")

# =========================
# Step 3: Embeddings
# =========================
embedding = OllamaEmbeddings(model="nomic-embed-text")

# =========================
# Step 4: Vector Store
# =========================
vectorstore = Chroma.from_documents(
    documents=split_docs,
    embedding=embedding,
    collection_name="mumbai_rag"
)

# =========================
# Step 5: Retriever
# =========================
retriever = vectorstore.as_retriever(
    search_type="similarity",   # cosine similarity
    search_kwargs={"k": 3}
)

# =========================
# Step 6: Debug Retriever
# =========================
def debug_retrieval(query):
    print("\n===== RETRIEVED CHUNKS =====\n")
    
    docs = retriever.invoke(query)   # ✅ FIXED
    
    for i, d in enumerate(docs):
        print(f"Retrieved {i+1}:\n{d.page_content}\n{'-'*50}")
    
    return docs

# =========================
# Step 7: Prompt
# =========================
prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the context below.

Context:
{context}

Question:
{question}
""")

# =========================
# Step 8: LLM
# =========================
llm = OllamaLLM(model="phi3")

# =========================
# Step 9: Format Docs
# =========================
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# =========================
# Step 10: LCEL RAG Chain
# =========================
rag_chain = (
    {
        "context": lambda x: format_docs(debug_retrieval(x["question"])),
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# =========================
# Step 11: Query
# =========================
query = "What factors contributed to Mumbai becoming India’s financial capital?"

response = rag_chain.invoke({"question": query})

print("\n===== FINAL ANSWER =====\n")
print(response)