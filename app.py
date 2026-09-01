"""
Streamlit demo UI for the LangChain-based RAG Q&A system.

Run with:  streamlit run app.py
Prereqs:   Ollama running locally (`ollama serve`) with a model pulled,
           e.g. `ollama pull llama3.2` or `ollama pull mistral`.

Unlike the original version, there is no `data/` folder to pre-populate:
upload the documents you want to search directly in the sidebar.
"""
import os
import tempfile
import time

import streamlit as st

from src.pipeline import RAGPipeline

st.set_page_config(page_title="RAG Q&A System", page_icon="📚", layout="wide")

st.title("📚 RAG Q&A over your documents")
st.caption(
    "document loaders + RecursiveCharacterTextSplitter + HuggingFace "
    "embeddings + Chroma + BM25 + Reciprocal Rank Fusion(RRF) + CrossEncoderReranker "
    "+ ChatOllama (llama3.2 / mistral)"
)

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
    st.session_state.indexed = False

with st.sidebar:
    st.header("1. Upload documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT or Markdown files to search",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    st.header("2. Model")
    model_name = st.selectbox("Ollama model", ["llama3.2", "mistral"], index=0)
    use_reranker = st.checkbox("Use cross-encoder reranker", value=True)

    build_clicked = st.button(
        "Build / rebuild index", type="primary", disabled=not uploaded_files
    )

    if build_clicked and uploaded_files:
        with st.spinner("Saving uploads, chunking, embedding, and indexing..."):
            tmp_dir = tempfile.mkdtemp()
            file_paths = []
            for f in uploaded_files:
                path = os.path.join(tmp_dir, f.name)
                with open(path, "wb") as out:
                    out.write(f.getbuffer())
                file_paths.append(path)

            pipeline = RAGPipeline(llm_model=model_name)
            n_chunks = pipeline.build_index_from_files(file_paths, reset=True)
            st.session_state.pipeline = pipeline
            st.session_state.indexed = True
        st.success(f"Indexed {n_chunks} chunks from {len(uploaded_files)} file(s).")

    if st.session_state.indexed:
        st.metric("Chunks indexed", len(st.session_state.pipeline.documents))

    st.divider()
    st.header("Retrieval settings")
    top_k = st.slider("Top-K chunks used for answer", 1, 10, 5)

st.divider()

if not st.session_state.indexed:
    st.info(
        "👈 Upload the PDF/.txt/.md files you want to search in the sidebar, "
        "then click **Build / rebuild index**."
    )
else:
    query = st.text_input("Ask a question about your uploaded documents:")
    if query:
        with st.spinner("Retrieving (BM25 + dense + RRF + rerank) and generating..."):
            t0 = time.perf_counter()
            result = st.session_state.pipeline.ask(query, top_k=top_k)
            t1 = time.perf_counter()

        st.markdown("### Answer")
        st.write(result.answer)

        c1, c2, c3 = st.columns(3)
        c1.metric("Retrieval time", f"{result.retrieval_latency_s:.2f}s")
        c2.metric("Generation time", f"{result.generation_latency_s:.2f}s")
        c3.metric("Total time", f"{t1 - t0:.2f}s")

        st.markdown("### Sources")
        for s in result.sources:
            source = s.metadata.get("source", "unknown")
            page = s.metadata.get("page", "?")
            with st.expander(f"{source} — page {page}"):
                st.write(s.page_content)
