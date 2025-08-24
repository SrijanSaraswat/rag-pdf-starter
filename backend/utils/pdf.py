import fitz  # PyMuPDF
from typing import List, Dict

def extract_pdf_text_with_pages(path: str) -> List[Dict]:
    """Return a list of {page, text} dicts for a PDF."""
    doc = fitz.open(path)
    results = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text")
        if text and text.strip():
            results.append({"page": i, "text": text})
    doc.close()
    return results
