# RAG PDF Starter — FastAPI + FAISS + Streamlit

An end-to-end starter kit to ingest PDFs, build embeddings, store them in FAISS, and answer questions with Retrieval-Augmented Generation (RAG).

## ✨ Features
- Upload one or more PDFs
- Extract & chunk text (with page numbers)
- Generate embeddings (HuggingFace **or** OpenAI)
- Store vectors locally in **FAISS** with persistent metadata
- Query via FastAPI endpoint with RAG
- Simple Streamlit chat UI (ChatGPT-style)
- Returns sources & page numbers

## 🧰 Tech
- **Backend**: FastAPI
- **PDF**: PyMuPDF
- **Embeddings**: sentence-transformers (default) or OpenAI
- **Vector DB**: FAISS (local)
- **Frontend**: Streamlit

## 📦 Quickstart

### 1) Create & activate env
```bash
python -m venv .venv
# Windows:
. .venv/Scripts/activate
# Mac/Linux:
source .venv/bin/activate
```

### 2) Install deps
```bash
pip install -r requirements.txt
```

### 3) Configure
Copy `.env.example` → `.env` and edit as needed (optional if using HF embeddings & no LLM).

### 4) Run backend
```bash
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

### 5) Run frontend
In a new terminal (same venv):
```bash
streamlit run frontend/streamlit_app.py
```

By default Streamlit uses `http://localhost:8501` and talks to the API at `http://localhost:8000`.

## 🗂️ Data Persistence
- FAISS index is stored at `backend/data/index.faiss`
- Metadata for each vector is stored in `backend/data/meta.jsonl`

## 🧪 Test (optional)
```bash
python -m backend.utils.chunker_test
```

## 🧱 Docker (optional)
```bash
docker build -t rag-pdf .
docker run -p 8000:8000 -p 8501:8501 rag-pdf
```

## 📝 Notes
- If you do **not** set any OpenAI key, the system will use HuggingFace sentence-transformers for embeddings. For the answer generation, if `LLM_PROVIDER=none`, the API returns a "context-only" answer so you can see RAG working even without an LLM.
- You can re-ingest PDFs at any time; vectors for new files will be appended.
- A sample `samples/AI-assignment.pdf` has been included (copied from your upload).

## 📁 Project Structure
```
backend/
  app.py
  models/
    embeddings.py
    llm.py
  utils/
    pdf.py
    chunker.py
    chunker_test.py
  vectorstore/
    faiss_store.py
  data/
frontend/
  streamlit_app.py
samples/
  AI-assignment.pdf
requirements.txt
.env.example
README.md
Dockerfile
.gitignore
```

## ⚠️ Known Limits
- This starter uses basic chunking and prompt templates; tune for your use case.
- FAISS is local; for multi-instance deployments, switch to a hosted vector DB (Pinecone, Weaviate, Chroma Server).
