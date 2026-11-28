"""Answer generators. The default needs no API key and cannot invent text."""
from __future__ import annotations

import os
import re
from typing import Protocol

import httpx

from .retriever import Hit


class Generator(Protocol):
    def generate(self, question: str, hits: list[Hit]) -> str: ...


class ExtractiveGenerator:
    """Return the most relevant sentence(s) of the retrieved passages, verbatim."""

    def generate(self, question: str, hits: list[Hit]) -> str:
        from .retriever import tokenize

        q = set(tokenize(question))
        best: list[tuple[int, str]] = []
        for rank, h in enumerate(hits[:2]):
            for s in re.split(r"(?<=[.!?])\s+", h.chunk.text):
                overlap = len(q & set(tokenize(s)))
                if overlap:
                    best.append((overlap * 10 - rank, s.strip()))
        best.sort(reverse=True)
        if not best:
            return ""
        # Drop sentences that only share a stray word with the question.
        strongest = best[0][0] // 10
        keep = [s for score, s in best if score // 10 >= max(1, (strongest + 1) // 2)]
        return " ".join(keep[:2])


class OpenAICompatGenerator:
    """Any OpenAI-compatible /chat/completions endpoint (set LLM_BASE_URL, LLM_API_KEY, LLM_MODEL)."""

    def __init__(self, base_url: str, api_key: str, model: str, client: httpx.Client | None = None):
        self.base_url, self.api_key, self.model = base_url.rstrip("/"), api_key, model
        self.client = client or httpx.Client(timeout=30)

    def generate(self, question: str, hits: list[Hit]) -> str:
        context = "\n\n".join(f"[{i + 1}] {h.chunk.text}" for i, h in enumerate(hits))
        prompt = (
            "Answer using ONLY the numbered passages. Cite them like [1]. "
            "If they do not contain the answer, say you don't know.\n\n"
            f"{context}\n\nQuestion: {question}"
        )
        r = self.client.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "temperature": 0,
                  "messages": [{"role": "user", "content": prompt}]},
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


def generator_from_env() -> Generator:
    if os.getenv("LLM_BASE_URL") and os.getenv("LLM_API_KEY"):
        return OpenAICompatGenerator(os.environ["LLM_BASE_URL"], os.environ["LLM_API_KEY"],
                                     os.getenv("LLM_MODEL", "gpt-4o-mini"))
    return ExtractiveGenerator()
