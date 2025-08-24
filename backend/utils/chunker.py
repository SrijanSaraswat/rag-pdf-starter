from typing import List, Dict

def split_text(text: str, max_tokens: int = 500, overlap: int = 50) -> List[str]:
    """A simple token-approx chunker by whitespace count (approx tokens).
    You can replace with tiktoken or more sophisticated logic later."""
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max_tokens - overlap if max_tokens > overlap else max_tokens
    for start in range(0, len(words), step):
        chunk_words = words[start:start + max_tokens]
        chunks.append(" ".join(chunk_words))
        if start + max_tokens >= len(words):
            break
    return chunks

def chunk_pages(pages: List[Dict], max_tokens: int = 500, overlap: int = 50) -> List[Dict]:
    """Convert page texts to chunks with metadata (page)."""
    out = []
    for p in pages:
        for ch in split_text(p["text"], max_tokens=max_tokens, overlap=overlap):
            out.append({"page": p["page"], "text": ch})
    return out
