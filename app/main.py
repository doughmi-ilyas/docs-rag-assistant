from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .chunking import chunk_document
from .llm import Generator, generator_from_env
from .retriever import BM25Index
from .store import build_index

DOCS_DIR = Path(os.getenv("DOCS_DIR", Path(__file__).resolve().parent.parent / "data" / "docs"))
NO_ANSWER = "I could not find this in the documents."


STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_DOCS = 5
MAX_DOC_CHARS = 50_000


class UserDocument(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1, max_length=MAX_DOC_CHARS)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=3, ge=1, le=10)
    # Optional: ask about the visitor's own text instead of the bundled documents.
    # Held in memory for this request only, never stored.
    documents: list[UserDocument] | None = Field(default=None, max_length=MAX_DOCS)


class Source(BaseModel):
    id: str
    source: str
    heading: str
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    grounded: bool
    sources: list[Source]


def create_app(docs_dir: Path = DOCS_DIR, generator: Generator | None = None) -> FastAPI:
    app = FastAPI(title="docs-rag-assistant", version="0.1.0")
    index = build_index(docs_dir)
    gen = generator or generator_from_env()

    @app.get("/", include_in_schema=False)
    def root():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/documents")
    def documents():
        names: dict[str, int] = {}
        for c in index.chunks:
            names[c.source] = names.get(c.source, 0) + 1
        return [{"name": n, "chunks": k} for n, k in sorted(names.items())]

    @app.get("/health")
    def health():
        return {"status": "ok", "chunks": len(index.chunks)}

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest):
        active = index
        if req.documents:
            chunks = [c for d in req.documents for c in chunk_document(d.name, d.text)]
            active = BM25Index(chunks)
        hits = active.search(req.question, req.k)
        if not hits:
            return AskResponse(answer=NO_ANSWER, grounded=False, sources=[])
        try:
            answer = gen.generate(req.question, hits) or NO_ANSWER
        except Exception as exc:  # LLM backend down: fail clearly, never invent
            raise HTTPException(status_code=502, detail="generator unavailable") from exc
        sources = [Source(id=h.chunk.id, source=h.chunk.source, heading=h.chunk.heading,
                          score=round(h.score, 3), text=h.chunk.text) for h in hits]
        return AskResponse(answer=answer, grounded=answer != NO_ANSWER, sources=sources)

    return app


app = create_app()
