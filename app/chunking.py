"""Split markdown documents into overlapping, heading-aware chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    heading: str
    text: str


def chunk_document(source: str, text: str, max_words: int = 80, overlap: int = 15) -> list[Chunk]:
    """Cut a markdown text into chunks of at most ``max_words`` words.

    Sections are split on headings first so a chunk never mixes two topics;
    long sections are then cut with a sliding window of ``overlap`` words.
    """
    if max_words <= overlap:
        raise ValueError("max_words must be greater than overlap")
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        m = re.match(r"^#{1,6}\s+(.*)", line)
        if m:
            sections.append((m.group(1).strip(), []))
        else:
            sections[-1][1].append(line)
    chunks: list[Chunk] = []
    for heading, lines in sections:
        words = " ".join(lines).split()
        if not words:
            continue
        step = max_words - overlap
        for start in range(0, len(words), step):
            window = words[start : start + max_words]
            chunks.append(Chunk(f"{source}#{len(chunks)}", source, heading, " ".join(window)))
            if start + max_words >= len(words):
                break
    return chunks
