# Documents and RAG (backend)

Upload PDF, DOCX, TXT or Markdown files and let the chat model answer from them,
fully offline. This feature is self-contained: it adds new modules and touches
only two existing files (`app.py` registers the router, `requirements.txt` adds
dependencies).

```
upload  -> extract text -> clean -> chunk -> embed -> vector store
chat    -> embed question -> top-k search -> add excerpts to the prompt -> answer + sources
```

## Setup

1. `pip install -r requirements.txt`
2. Put a small GGUF **embedding** model in the models folder (`api/models/`),
   for example `nomic-embed-text-v1.5.Q8_0.gguf`.
3. Add to `api/.env`:

   ```
   EMBEDDING_MODEL_FILE=nomic-embed-text-v1.5.Q8_0.gguf
   # nomic models need these two prefixes; other models usually do not:
   EMBEDDING_DOC_PREFIX="search_document: "
   EMBEDDING_QUERY_PREFIX="search_query: "
   ```
   Keep the quotes: without them the trailing space is dropped.
4. Start the backend as usual. The embedding model is started automatically the
   first time it is needed (a second `llama-server`, on ports 8200-8299) and runs
   next to the chat model. You do not load it by hand.

## Try it without any UI

```bash
curl -F "file=@notes.pdf" http://127.0.0.1:8000/api/documents
curl http://127.0.0.1:8000/api/documents            # wait for status INDEXED

# retrieval only, no chat model needed: is the right text found?
curl -X POST http://127.0.0.1:8000/api/documents/search \
  -H 'Content-Type: application/json' \
  -d '{"query": "what is chlorophyll?", "top_k": 3}'

# full RAG chat (load a chat model first on the Models page)
curl -X POST http://127.0.0.1:8000/api/rag/chat \
  -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "what is chlorophyll?"}]}'
```

Interactive docs: http://127.0.0.1:8000/docs

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/documents` | Upload (multipart `file`). Indexing runs in the background |
| GET | `/api/documents` | List with status `PROCESSING`, `INDEXED` or `ERROR` |
| GET | `/api/documents/{id}` | One document plus a chunk preview |
| PATCH | `/api/documents/{id}` | `{"enabled": bool}`: use as chat context |
| POST | `/api/documents/{id}/reindex` | Re-chunk and re-embed the stored original |
| DELETE | `/api/documents/{id}` | Delete document, chunks, vectors and file |
| DELETE | `/api/documents` | Delete everything |
| POST | `/api/documents/search` | Retrieval only |
| GET | `/api/rag/embedding` | Embedding model config, settings, state, warnings |
| POST | `/api/rag/embedding/load` | Start the embedding server now |
| POST | `/api/rag/embedding/unload` | Stop it and free its memory |
| POST | `/api/rag/chat` | Chat with retrieved context; reply gains `sources` |
| POST | `/api/rag/chat/stream` | Streaming; first SSE event is `{"sources": [...]}` |

`/api/rag/chat*` accept everything `/api/chat*` accepts (conversation id,
regenerate, sampling settings) plus `top_k`. They retrieve context and then hand
the request to the existing chat handlers, so conversations behave exactly as in
plain chat. The excerpts go into the prompt only: the database stores the user's
own message, never the retrieved text.

## Settings (environment variables)

Embedding model and resources

| Variable | Default | Meaning |
| --- | --- | --- |
| `EMBEDDING_MODEL_FILE` | (unset) | GGUF file inside `MODELS_DIR` |
| `EMBEDDING_BASE_URL` | (unset) | Use an embedding server you run yourself instead |
| `EMBEDDING_CONTEXT` | `512` | Tokens per chunk the server accepts (also `-b` / `-ub`) |
| `EMBEDDING_POOLING` | `mean` | `mean`, `cls`, `last`, `rank` or `none`; match the model |
| `EMBEDDING_GPU_LAYERS` | `MODEL_GPU_LAYERS` | `-ngl` for the embedding server |
| `EMBEDDING_THREADS` | `MODEL_THREADS` | `-t` for the embedding server |
| `EMBEDDING_BATCH_SIZE` | `16` | Chunks per `/v1/embeddings` request |
| `EMBEDDING_PORT_START` / `_END` | `8200` / `8299` | Port range (kept apart from the chat servers) |
| `EMBEDDING_DOC_PREFIX` / `EMBEDDING_QUERY_PREFIX` | empty | Task prefixes some models need |

Documents and retrieval

| Variable | Default | Meaning |
| --- | --- | --- |
| `DOCUMENTS_DIR` | `api/documents` | Stored originals (git-ignored automatically) |
| `MAX_UPLOAD_MB` | `25` | Upload size limit |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | Characters (about 4 per token) |
| `RAG_TOP_K` | `4` | Excerpts retrieved per question |
| `RAG_MIN_SCORE` | `0.25` | Cosine similarity floor; see the note below |
| `RAG_MAX_CONTEXT_CHARS` | `4000` | Cap on the excerpts added to the prompt |
| `VECTOR_BACKEND` | `sqlite` | `sqlite` (numpy search) or `chroma` |
| `VECTOR_DB_DIR` | `api/vectordb` | Chroma data (git-ignored automatically) |

For Chroma: `pip install -r requirements-chroma.txt` and `VECTOR_BACKEND=chroma`.

## Things to know

- **Tune `RAG_MIN_SCORE` for your embedding model.** Similarity scores are not
  comparable across models. Use `/api/documents/search` with a few real
  questions: raise the value if unrelated text comes back, lower it if good
  matches are dropped.
- **Chunks must fit the embedder.** Keep `CHUNK_SIZE` (characters) below about
  three times `EMBEDDING_CONTEXT` (tokens). `GET /api/rag/embedding` reports a
  warning when it is not.
- **Changing the embedding model makes existing documents stale.** They show
  `stale: true` and are skipped by search until re-indexed.
- **Scanned PDFs** have no text layer and end in `ERROR`. OCR is not supported.
- **Top-k retrieval answers specific questions.** It does not summarize a whole
  document.
- Documents interrupted by a crash or restart are flagged `ERROR` on first use;
  use re-index to retry.
- The default context window is 4096 tokens. `RAG_TOP_K` times the chunk size
  has to leave room for the conversation and the answer.

## Tests

```bash
python -m unittest discover -s api/tests -v
```

The RAG tests are the `test_rag_*.py` files. They need no model: a stub
`llama-server` and a fake embedder stand in for llama.cpp.
