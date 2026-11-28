# docs-rag-assistant

A small FastAPI service that answers questions **from your own markdown documents** and shows the passages it used, so every answer can be checked.

**Live demo:** <https://docs-rag-assistant.dockhosting.cloud/docs> (hosted on DockHosting, sample documents only; try `POST /ask`).

## Why
Chat models invent answers. This service retrieves the relevant passages first, answers only from them, and says "I could not find this in the documents" when nothing matches.

## How it works
1. `app/chunking.py`: markdown is cut by heading, then into overlapping windows of ~80 words.
2. `app/retriever.py`: BM25 ranking written in pure Python (no model download, runs on a small server). It is a deliberately simple baseline: no embeddings yet.
3. `app/llm.py`: the answer step is pluggable.
   - default: `ExtractiveGenerator` returns the best sentences of the retrieved passages verbatim (no API key, cannot hallucinate);
   - optional: any OpenAI-compatible endpoint (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`), prompted to answer only from numbered passages and cite them.
4. `app/main.py`: `POST /ask` returns `answer`, `grounded` and `sources` (file, heading, score, text). If the LLM backend fails the API returns 502, never a made-up answer.

## Run
```bash
pip install -r requirements.txt
uvicorn app.main:app --port 8000
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"How do I undo a published commit?"}'
```
Or `docker compose up` (the image is built and smoke-tested in CI). Put your own `.md` files in `data/docs/` (or set `DOCS_DIR`). Interactive docs at `/docs`.

## Tests and evaluation
```bash
pip install -r requirements-dev.txt
pytest -q            # 11 tests: chunking, ranking, API, error paths, mocked LLM call
python eval/run_eval.py
```
Result on the bundled sample (4 short documents, 10 hand-written questions): **hit@3 = 1.0, MRR = 1.0**.

## Limits (honest)
- The evaluation set is tiny and the sample corpus is easy, so 1.0 only shows the pipeline works. It is not a benchmark. Test it on your own documents before trusting it.
- BM25 matches words, not meaning: paraphrases with no shared words can be missed. Next step: add an embedding retriever and compare both with the same eval script.
- The OpenAI-compatible generator is tested with a mocked HTTP transport only, not against a live model.
- No authentication, no document upload endpoint, in-memory index rebuilt at start.

## Licence
MIT
