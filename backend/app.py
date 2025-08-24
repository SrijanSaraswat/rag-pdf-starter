import os
from typing import List

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .utils.pdf import extract_pdf_text_with_pages
from .utils.chunker import chunk_pages
from .models.embeddings import EmbeddingsBackend
from .models.llm import LLMBackend
from .vectorstore.faiss_store import FaissStore

import numpy as np

app = FastAPI(title="RAG PDF Starter")


# CORS for local Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy singletons
_EMB = EmbeddingsBackend()
_STORE = FaissStore(dim=_EMB.dim)
_LLM = LLMBackend()

class QueryIn(BaseModel):
    question: str
    k: int = 4

class QueryOut(BaseModel):
    answer: str
    contexts: List[dict]

@app.get("/health")
def health():
    return {"status": "ok", "dim": _EMB.dim, "vectors": len(_STORE.meta)}

@app.post("/ingest")
async def ingest(files: List[UploadFile] = File(...), max_tokens: int = Form(500), overlap: int = Form(50)):
    texts = []
    metadatas = []
    for uf in files:
        # Save temp file
        tmp_path = os.path.join("/tmp", uf.filename)
        with open(tmp_path, "wb") as f:
            f.write(await uf.read())

        pages = extract_pdf_text_with_pages(tmp_path)
        chunks = chunk_pages(pages, max_tokens=max_tokens, overlap=overlap)
        for ch in chunks:
            texts.append(ch["text"])
            metadatas.append({
                "text": ch["text"],
                "page": ch["page"],
                "source": uf.filename
            })

    if not texts:
        return {"added": 0}

    embs = _EMB.embed(texts)  # normalized
    _STORE.add(embs, metadatas)
    return {"added": len(texts)}

@app.post("/query", response_model=QueryOut)
def query(q: QueryIn):
    q_vec = _EMB.embed([q.question])[0]
    hits = _STORE.search(q_vec, k=q.k)
    contexts = []
    for idx, score in hits:
        md = _STORE.get(idx)
        md_out = {"text": md.get("text",""), "source": md.get("source",""), "page": md.get("page", 0), "score": score}
        contexts.append(md_out)

    answer = _LLM.answer(q.question, contexts)
    return QueryOut(answer=answer, contexts=contexts)
