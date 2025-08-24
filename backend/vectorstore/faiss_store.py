import os, json
from typing import List, Dict, Tuple
import numpy as np
import faiss

META_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "meta.jsonl")
INDEX_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "index.faiss")

def _ensure_dirs():
    d = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(d, exist_ok=True)

class FaissStore:
    def __init__(self, dim: int):
        _ensure_dirs()
        self.dim = dim
        self.index = None
        self.meta: List[Dict] = []
        self._load()

    def _load(self):
        # Load metadata
        if os.path.exists(META_PATH):
            with open(META_PATH, "r", encoding="utf-8") as f:
                self.meta = [json.loads(line) for line in f]
        else:
            self.meta = []

        # Load FAISS if present
        if os.path.exists(INDEX_PATH):
            self.index = faiss.read_index(INDEX_PATH)
        else:
            self.index = faiss.IndexFlatIP(self.dim)

    def _save(self):
        # Save index & metadata
        faiss.write_index(self.index, INDEX_PATH)
        with open(META_PATH, "w", encoding="utf-8") as f:
            for m in self.meta:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")

    def add(self, embeddings: np.ndarray, metadatas: List[Dict]):
        assert embeddings.shape[0] == len(metadatas)
        # FAISS expects float32
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype("float32")
        ids = np.arange(len(self.meta), len(self.meta) + embeddings.shape[0])
        self.index.add(embeddings)
        # attach internal ids for traceability
        for i, md in zip(ids, metadatas):
            md = dict(md)
            md["id"] = int(i)
            self.meta.append(md)
        self._save()

    def search(self, query_vec: np.ndarray, k: int = 5):
        if query_vec.ndim == 1:
            query_vec = query_vec[None, :]
        D, I = self.index.search(query_vec.astype("float32"), k)
        results = []
        for idx, score in zip(I[0].tolist(), D[0].tolist()):
            if idx == -1:
                continue
            results.append((idx, float(score)))
        return results

    def get(self, idx: int) -> Dict:
        return self.meta[idx] if 0 <= idx < len(self.meta) else {}
