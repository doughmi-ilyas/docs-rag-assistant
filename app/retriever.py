"""BM25 retriever in pure Python (no model download, runs anywhere)."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .chunking import Chunk

_TOKEN = re.compile(r"[a-z0-9àâçéèêëîïôûùüÿœ]+")
STOPWORDS = frozenset(
    ["the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "for", "on", "with", "by", "it", "this", "that", "as", "at", "be", "from", "how", "what", "do", "does", "did", "i", "you", "my", "me", "can", "could", "should", "would", "which", "when", "where", "who", "why", "there", "about", "if", "so", "make", "made", "up", "mon", "ma", "mes", "comment", "quoi", "faire", "le", "la", "les", "un", "une", "des", "de", "du", "et", "en", "est", "pour", "sur", "dans", "que", "qui", "par", "au", "aux", "ce"]
)


def _stem(token: str) -> str:
    """Very light plural folding ("commits" -> "commit"). Not a real stemmer."""
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    coverage: float = 1.0  # share of the question's distinct words found in the chunk


NEGATIONS = frozenset(["not", "no", "never"])


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self._tf = [Counter(tokenize(c.heading + " " + c.text)) for c in chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = (sum(self._len) / len(chunks)) if chunks else 0.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(chunks)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k: int = 3, min_coverage: float = 0.6) -> list[Hit]:
        """Top-k chunks. A chunk must contain at least ``min_coverage`` of the question's
        distinct words, so one shared stray word (e.g. "key") is not enough to answer."""
        terms = tokenize(query)
        distinct = set(terms)
        hits = []
        for i, tf in enumerate(self._tf):
            score = 0.0
            # A negated question must not be answered by a passage that never says the negation.
            if any(t not in tf for t in distinct & NEGATIONS):
                continue
            matched = sum(1 for t in distinct if tf.get(t, 0))
            if not distinct or matched / len(distinct) < min_coverage:
                continue
            for t in terms:
                f = tf.get(t, 0)
                if not f:
                    continue
                norm = f + self.k1 * (1 - self.b + self.b * self._len[i] / (self._avg or 1))
                score += self._idf[t] * f * (self.k1 + 1) / norm
            if score > 0:
                hits.append(Hit(self.chunks[i], score, round(matched / len(distinct), 2)))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:k]
