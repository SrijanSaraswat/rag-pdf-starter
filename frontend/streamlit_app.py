import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG PDF Starter", page_icon="📄", layout="wide")

st.title("📄 RAG PDF Starter — Chat with your PDFs")
st.caption("FastAPI + FAISS + sentence-transformers/OpenAI + Streamlit")


with st.sidebar:
    st.header("⚙️ Settings")
    api_url = st.text_input("API URL", API_URL)
    top_k = st.slider("Top-K Chunks", 1, 10, 4)
    st.divider()
    st.subheader("Ingest PDFs")
    files = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)
    max_tokens = st.number_input("Chunk size (approx tokens)", 200, 1200, 500, step=50)
    overlap = st.number_input("Overlap", 0, 200, 50, step=10)
    if st.button("Ingest", use_container_width=True):
        if not files:
            st.warning("Please select at least one PDF.")
        else:
            with st.spinner("Ingesting PDFs..."):
                # Build multipart form
                data = {"max_tokens": str(max_tokens), "overlap": str(overlap)}
                fls = [("files", (f.name, f.read(), "application/pdf")) for f in files]
                r = requests.post(f"{api_url}/ingest", files=fls, data=data, timeout=300)
            if r.ok:
                st.success(f"Ingested: {r.json()}")
            else:
                st.error(f"Error: {r.status_code} — {r.text}")

st.markdown("---")

# Health check
try:
    health = requests.get(f"{api_url}/health", timeout=10).json()
    st.info(f"Index status: {health}")
except Exception as e:
    st.error(f"API not reachable at {api_url}: {e}")

# Chat UI
if "chat" not in st.session_state:
    st.session_state.chat = []

for turn in st.session_state.chat:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])

q = st.chat_input("Ask a question about your PDFs...")
if q:
    st.session_state.chat.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                r = requests.post(f"{api_url}/query", json={"question": q, "k": top_k}, timeout=180)
                if r.ok:
                    data = r.json()
                    st.markdown(data["answer"])
                    with st.expander("Show sources"):
                        for i, ctx in enumerate(data["contexts"], 1):
                            st.markdown(f"**[{i}]** `{ctx['source']}` — page **{ctx['page']}** (score: {ctx['score']:.3f})\n\n> {ctx['text'][:1000]}...")
                else:
                    st.error(f"Error: {r.status_code} — {r.text}")
            except Exception as e:
                st.error(f"{e}")

