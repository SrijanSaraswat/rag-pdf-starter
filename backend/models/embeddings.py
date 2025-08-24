import os
import numpy as np
from typing import List

# HuggingFace
from sentence_transformers import SentenceTransformer

# OpenAI
from openai import OpenAI

def l2_normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    return v / n

class EmbeddingsBackend:
    def __init__(self):
        self.use_openai = str(os.getenv("USE_OPENAI_EMBEDDINGS", "false")).lower() == "true"
        if self.use_openai:
            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            self.openai_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")
            self._hf = None
            self.dim = 3072  # dim for text-embedding-3-large
        else:
            model_name = os.getenv("HF_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
            self._hf = SentenceTransformer(model_name)
            self.client = None
            # Do a dry run to infer dimension
            test_vec = self._hf.encode(["dimension probe"], convert_to_numpy=True)
            self.dim = int(test_vec.shape[1])

    def embed(self, texts: List[str]) -> np.ndarray:
        if self.use_openai:
            resp = self.client.embeddings.create(model=self.openai_model, input=texts)
            vecs = np.array([d.embedding for d in resp.data], dtype="float32")
        else:
            vecs = self._hf.encode(texts, show_progress_bar=False, convert_to_numpy=True).astype("float32")
        return l2_normalize(vecs)
