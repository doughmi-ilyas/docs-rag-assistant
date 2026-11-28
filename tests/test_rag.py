import pytest
from fastapi.testclient import TestClient

from app.chunking import chunk_document
from app.llm import ExtractiveGenerator, OpenAICompatGenerator
from app.main import DOCS_DIR, NO_ANSWER, create_app
from app.retriever import BM25Index, tokenize
from eval.run_eval import evaluate


def test_chunks_respect_headings_and_size():
    text = "# A\n" + "word " * 200 + "\n# B\nshort text"
    chunks = chunk_document("x.md", text, max_words=50, overlap=10)
    assert all(len(c.text.split()) <= 50 for c in chunks)
    assert {c.heading for c in chunks} == {"A", "B"}
    assert len({c.id for c in chunks}) == len(chunks)


def test_chunk_overlap_validation():
    with pytest.raises(ValueError):
        chunk_document("x.md", "text", max_words=10, overlap=10)


def test_tokenize_drops_stopwords():
    assert tokenize("The Docker image") == ["docker", "image"]


def test_bm25_ranks_relevant_first_and_ignores_unknown():
    idx = BM25Index(chunk_document("a.md", "# Cats\nCats purr.\n# Dogs\nDogs bark loudly."))
    assert idx.search("dogs bark", 1)[0].chunk.heading == "Dogs"
    assert idx.search("quantum", 3) == []


@pytest.fixture()
def client():
    return TestClient(create_app(DOCS_DIR, ExtractiveGenerator()))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["chunks"] > 0


def test_ask_returns_cited_sources(client):
    r = client.post("/ask", json={"question": "How do I undo a published commit?"})
    body = r.json()
    assert r.status_code == 200 and body["grounded"]
    assert body["sources"][0]["source"] == "git.md"
    assert "revert" in body["answer"]


def test_ask_out_of_scope_says_so(client):
    body = client.post("/ask", json={"question": "quantum entanglement"}).json()
    assert body == {"answer": NO_ANSWER, "grounded": False, "sources": []}


def test_ask_validation(client):
    assert client.post("/ask", json={"question": "a"}).status_code == 422
    assert client.post("/ask", json={"question": "valid question", "k": 99}).status_code == 422


def test_generator_failure_is_502():
    class Broken:
        def generate(self, q, hits):
            raise RuntimeError("down")

    c = TestClient(create_app(DOCS_DIR, Broken()))
    assert c.post("/ask", json={"question": "git branch"}).status_code == 502


def test_openai_compat_generator_with_mock_transport():
    import httpx

    def handler(request):
        assert request.headers["authorization"] == "Bearer k"
        return httpx.Response(200, json={"choices": [{"message": {"content": " Use revert [1]. "}}]})

    gen = OpenAICompatGenerator("http://llm/v1", "k", "m", httpx.Client(transport=httpx.MockTransport(handler)))
    hits = BM25Index(chunk_document("g.md", "# G\nUse git revert.")).search("revert")
    assert gen.generate("undo?", hits) == "Use revert [1]."


def test_retrieval_quality_floor():
    res = evaluate(k=3)
    assert res["hit@3"] >= 0.8, res
