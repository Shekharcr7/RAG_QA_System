"""
Streamlit demo UI for the local RAG Q&A system.

Run with:  streamlit run app.py
Prereqs:   Ollama running locally (ollama serve) with a model pulled,
           e.g. `ollama pull llama3.2`, and PDFs/txt files in ./data
"""
import time

import streamlit as st

from src.rag_pipeline import RAGPipeline

st.set_page_config(page_title="Local RAG Q&A", page_icon="📚", layout="wide")

st.title("📚 RAG Q&A over your documents")
st.caption("Fully local: sentence-transformers + Chroma + BM25 hybrid retrieval + Ollama LLM")

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
    st.session_state.indexed = False

with st.sidebar:
    st.header("Index")
    data_dir = st.text_input("Documents folder", value="data")
    if st.button("Build / rebuild index", type="primary"):
        with st.spinner("Ingesting, embedding, and indexing documents..."):
            pipeline = RAGPipeline()
            n_chunks = pipeline.build_index(data_dir, reset=True)
            st.session_state.pipeline = pipeline
            st.session_state.indexed = True
        st.success(f"Indexed {n_chunks} chunks.")

    if st.session_state.indexed:
        st.metric("Chunks indexed", st.session_state.pipeline.vector_store.count())

    st.divider()
    st.header("Retrieval settings")
    top_k = st.slider("Top-K chunks used for answer", 1, 10, 5)

st.divider()

if not st.session_state.indexed:
    st.info("👈 Add PDFs/.txt files to the `data/` folder, then click **Build / rebuild index**.")
else:
    query = st.text_input("Ask a question about your documents:")
    if query:
        with st.spinner("Retrieving and generating..."):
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
            with st.expander(f"{s.source} — page {s.page} (score: {s.score:.3f})"):
                st.write(s.text)
