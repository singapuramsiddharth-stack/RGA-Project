import os
import streamlit as st
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Load Gemini API Key
load_dotenv()
_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")
os.environ["GOOGLE_API_KEY"] = _api_key

st.set_page_config(page_title="Hybrid RAG Assistant", page_icon="🤖")
st.title("🤖 Qdrant Hybrid RAG Assistant")
st.caption("Pre-built Qdrant DB (Dense + BM25) + Gemini 2.0 Flash")

# 2. Load retriever — cached so the QdrantClient is opened exactly once
@st.cache_resource
def load_retriever():
    from qdrant_client import QdrantClient
    dense_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
    # force_disable_check_same_thread prevents the lock from being re-acquired
    # on Streamlit reruns within the same process
    client = QdrantClient(path="./qdrant_db", force_disable_check_same_thread=True)
    return QdrantVectorStore(
        client=client,
        collection_name="company_policy",
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
    )

@st.cache_resource
def load_llm():
    return ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)

qdrant = load_retriever()
llm = load_llm()

# 3. Ask Question & Display Answer
query = st.text_input(
    "Ask a question about the company policy:",
    placeholder="e.g., What is the budget code for AI researchers and how many wellness days do they get?"
)

if st.button("Ask") and query:
    with st.spinner("Searching Qdrant Hybrid DB..."):
        relevant_docs = qdrant.similarity_search(query, k=3)
        context = "\n\n".join([doc.page_content for doc in relevant_docs])

        prompt = f"Answer in clean Markdown using ONLY this context:\n{context}\n\nQuestion: {query}"
        response = llm.invoke(prompt)
        answer = response.content[0]["text"] if isinstance(response.content, list) else response.content

        st.markdown("### Answer")
        st.markdown(answer)

        with st.expander("View Retrieved Hybrid Chunks"):
            for i, doc in enumerate(relevant_docs, 1):
                st.markdown(f"**Chunk {i}:** {doc.page_content}")
