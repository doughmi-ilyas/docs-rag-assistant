# docs-rag-assistant

A small FastAPI service that answers questions **from your own markdown documents** and shows the passages it used, so every answer can be checked.

**Live demo:** <https://docs-rag-assistant.dockhosting.cloud/> (hosted on DockHosting; sample documents, or paste your own text). The API docs are at `/docs`.

![Answer with the passages it used](docs/screenshots/answer-desktop.png)

<img src="docs/screenshots/answer-phone.png" width="260" alt="The same page on a phone"> <img src="docs/screenshots/not-found.png" width="520" alt="A question the documents cannot answer">

## Why
Chat models invent answers. This service retrieves the relevant passages first, answers only from them, and says "I could not find this in the documents" when nothing matches.

## How it works
1. `app/chunking.py`: markdown is cut by heading, then into overlapping windows of ~80 words.
2. `app/retriever.py`: BM25 ranking written in pure Python (no model download, runs on a small server). It is a deliberately simple baseline: no embeddings yet.
3. `app/llm.py`: the answer step is pluggable.
   - default: `ExtractiveGenerator` returns the best sentences of the retrieved passages verbatim (no API key, cannot hallucinate);
   - optional: any OpenAI-compatible endpoint (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`), prompted to answer only from numbered passages and cite them.
4. `app/static/`: a small web page (plain HTML, CSS and JS, no build step). It shows a "grounded / not found" badge, the passages with the question's words highlighted, and an "own text" mode: your text is sent with the question, held in memory for that request only and never stored. `/?q=...` opens the page with a question already asked.
5. `app/main.py`: `POST /ask` (optional `documents`: up to 5, 50,000 characters each) returns `answer`, `grounded` and `sources` (file, heading, score, text). If the LLM backend fails the API returns 502, never a made-up answer.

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
pytest -q            # 20 tests: chunking, ranking, API, web page, own-text mode, limits, error paths, mocked LLM call
python eval/run_eval.py
```
Result on the bundled sample (4 short documents, 10 hand-written questions): **hit@3 = 0.9, MRR = 0.9**. The one miss is "How do I make a database backup?": the passage says "Backups are made with pg_dump" and never uses the word "database", so the relevance rule below rejects it. The service prefers saying "not found" to showing a wrong passage..

## Limits (honest)
- Relevance rule: a passage is used only if it contains at least 60 % of the question's distinct words (after removing common words and folding plurals). This stops one shared word ("key", "does") from returning an unrelated passage, but it also rejects correct passages that use different words. It is a simple rule, not a trained one.
- The evaluation set is tiny and the sample corpus is easy, so the score only shows the pipeline works. It is not a benchmark. Test it on your own documents before trusting it.
- BM25 matches words, not meaning: paraphrases with no shared words can be missed. Next step: add an embedding retriever and compare both with the same eval script.
- The OpenAI-compatible generator is tested with a mocked HTTP transport only, not against a live model.
- No authentication and no persistent upload: the bundled documents are loaded at start, and your own text lives only for one request.
- The extractive answer picks sentences; it does not rewrite or combine them. It keeps only sentences that share at least half as many words with the question as the best one.

## Licence
MIT
