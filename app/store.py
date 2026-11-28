from __future__ import annotations

from pathlib import Path

from .chunking import Chunk, chunk_document
from .retriever import BM25Index


def load_chunks(docs_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("**/*.md")):
        chunks += chunk_document(path.name, path.read_text(encoding="utf-8"))
    return chunks


def build_index(docs_dir: Path) -> BM25Index:
    return BM25Index(load_chunks(docs_dir))
