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


def test_root_serves_the_web_ui(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]


def test_documents_lists_bundled_files(client):
    names = {d["name"] for d in client.get("/documents").json()}
    assert {"git.md", "docker.md"} <= names


def test_ask_over_visitor_documents_only(client):
    doc = {"name": "mine.md", "text": "# Pets\nMy cat Miso sleeps on the red sofa every afternoon."}
    body = client.post("/ask", json={"question": "Where does Miso sleep?", "documents": [doc]}).json()
    assert body["grounded"] and body["sources"][0]["source"] == "mine.md"
    # the bundled documents are not searched when the visitor brings their own
    other = client.post("/ask", json={"question": "How do I undo a published commit?", "documents": [doc]}).json()
    assert other["grounded"] is False


def test_visitor_documents_are_bounded(client):
    big = {"name": "big.md", "text": "x" * 50_001}
    assert client.post("/ask", json={"question": "valid question", "documents": [big]}).status_code == 422
    many = [{"name": f"{i}.md", "text": "a b c"} for i in range(6)]
    assert client.post("/ask", json={"question": "valid question", "documents": many}).status_code == 422


def test_visitor_documents_are_not_kept(client):
    doc = {"name": "mine.md", "text": "# Pets\nMy cat Miso sleeps on the red sofa."}
    client.post("/ask", json={"question": "Where does Miso sleep?", "documents": [doc]})
    after = client.post("/ask", json={"question": "Where does Miso sleep?"}).json()
    assert all(src["source"] != "mine.md" for src in after["sources"])


def test_extractive_answer_drops_sentences_that_only_share_a_stray_word(client):
    body = client.post("/ask", json={"question": "How do I undo a published commit?"}).json()
    assert "revert" in body["answer"]
    assert "movable pointer" not in body["answer"]


def test_question_about_something_the_documents_do_not_cover_says_so(client):
    # "key" and "does" used to be enough to return an unrelated git passage.
    for q in ["What does a foreign key do?", "How do I protect an endpoint in FastAPI?"]:
        body = client.post("/ask", json={"question": q}).json()
        assert body["grounded"] is False and body["sources"] == [], q


def test_sources_only_list_passages_that_cover_the_question(client):
    body = client.post("/ask", json={"question": "How do I undo a published commit?"}).json()
    assert [s["heading"] for s in body["sources"]] == ["Undoing things"]


def test_plural_and_singular_match():
    from app.retriever import tokenize
    assert tokenize("commits") == tokenize("commit")
    assert tokenize("status") == ["status"]


def test_negation_words_are_kept_as_tokens():
    assert tokenize("do not undo") == ["not", "undo"]


def test_question_with_not_is_not_answered_by_the_opposite_advice(client):
    body = client.post("/ask", json={"question": "How do I not undo a published commit?"}).json()
    assert body["grounded"] is False


def test_second_passage_sentence_with_half_the_overlap_is_kept():
    import inspect

    from app.chunking import Chunk
    from app.retriever import Hit
    fields = [f for f in inspect.signature(Chunk).parameters]
    mk = lambda t: Chunk(**{f: (t if f == "text" else "h" if f == "heading" else "d.md" if f == "source" else 0 if f in ("index", "position") else "id1") for f in fields})
    hits = [Hit(mk("alpha beta gamma delta."), 2.0), Hit(mk("alpha beta."), 1.0)]
    out = ExtractiveGenerator().generate("alpha beta gamma delta", hits)
    assert "alpha beta." in out
