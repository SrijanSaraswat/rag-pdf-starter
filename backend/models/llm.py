import os
from typing import List, Dict
from openai import OpenAI

SYS_PROMPT = """You are a helpful assistant that answers ONLY using the provided context from documents.
If the context does not contain the answer, say: 'I don't know based on the provided documents.'
Cite sources in square brackets like [1], [2] mapped to items in `citations`."""

def build_prompt(question: str, contexts: List[Dict]) -> str:
    numbered = []
    for i, c in enumerate(contexts, 1):
        src = c.get("source", "unknown")
        page = c.get("page", "?")
        numbered.append(f"[{i}] (p.{page}) {src}:\n" + c.get("text",""))
    context_block = "\n\n".join(numbered[:10])
    return f"{SYS_PROMPT}\n\nContext:\n{context_block}\n\nQuestion: {question}\nAnswer:"

class LLMBackend:
    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "openai").lower()
        if self.provider == "openai":
            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            self.model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
        else:
            self.client = None

    def answer(self, question: str, contexts: List[Dict]) -> str:
        if self.provider == "none" or self.client is None:
            # Return concatenated context as a demo fallback.
            return "\n\n".join([c.get("text","") for c in contexts[:3]])

        prompt = build_prompt(question, contexts)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a precise assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()
