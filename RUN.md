# IntelliDoc

The FastAPI backend accepts a temporary set of PDFs, indexes their searchable text, retrieves ranked passages, and answers conversational questions about the active set. The React frontend provides PDF upload, chat, citations, and conversation controls.

See [PRODUCT.md](PRODUCT.md) for the intended audience, workflow, and first-release constraints.

The [backend API contract](backend/openapi.json) describes ingestion, retrieval, and chat. Open it in an OpenAPI 3.1 viewer to inspect request bodies, response schemas, and errors. FastAPI's live `/docs` lists the routes implemented by the running server.

See the [project roadmap](ROADMAP.md) for the planned multi-PDF RAG workflow, [answer behavior](ROADMAP.md#answer-behavior-and-acceptance-cases), [evaluation baseline](ROADMAP.md#evaluation-baseline), and [query strategy experiments](ROADMAP.md#query-strategy-experiments).

## Requirements

- Python 3.12–3.14 and [uv](https://docs.astral.sh/uv/)
- Node.js 22.12 or newer in the 22.x series, and npm
- Docker Engine with the Compose plugin for indexing PDFs

The locked PyTorch and Torchvision wheels support Linux with glibc 2.28 or newer on x86-64 and ARM64, Windows x86-64, and macOS 14 or newer on Apple silicon.

## Install

Start in the repository root.

```sh
cd backend
uv sync --locked
cd ../frontend
npm ci
```

uv installs PyTorch from its CPU index on Linux and Windows. On macOS it uses the PyTorch wheels on PyPI.
The backend environment uses about 1.5 GiB on this Linux system, excluding downloads, caches, Docker images, and model weights.

## Project storage

Paths below are relative to the repository root. Run uv commands from `backend/` and npm commands from `frontend/` as shown. Load `backend/cache.env` with `--env-file cache.env` on model-aware uv runs so Docling, Hugging Face, and Torch use the project caches.

| Contents | Location |
| --- | --- |
| Weaviate index and database state | `data/weaviate/` |
| Extracted Markdown | `data/extracted/` |
| PDF uploads awaiting processing | `data/ingestions/<set_id>/` |
| Model weights and library caches | `local_cache/huggingface/`, `local_cache/docling/`, `local_cache/torch/`, `local_cache/xdg/` |
| Package downloads | `local_cache/uv/`, `local_cache/npm/` |
| Installed dependencies | `backend/.venv/`, `frontend/node_modules/` |

The repository ignores `data/` and `local_cache/`. Docker Engine manages its own images, container layers, and logs in its host storage. The MiniLM weights ship inside the embedding image.

## Start

Open two terminals from the repository root. The frontend and API health check can run before Docker is installed.

Start the API in the first terminal.

```sh
cd backend
uv run --locked --env-file cache.env uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Start the frontend in the second terminal.

```sh
cd frontend
npm run dev
```

The frontend is at <http://127.0.0.1:5173>, API documentation is at <http://127.0.0.1:8000/docs>, and the health endpoint is at <http://127.0.0.1:8000/api/health>. The frontend checks API health and proxies `/api` requests to the local backend.

### Frontend workspace

Press Ctrl+K (Cmd+K on macOS) to open and focus question search. Escape clears the search, then closes the sidebar on mobile.

Add searchable PDFs in the chat composer. The interface polls processing status and enables questions after the full set is ready. If a PDF fails, replace it from its document row. On the empty screen, select a suggested question to fill the composer, then edit it before sending. Answers display Markdown, code highlighting, citations by filename and page, unanswered items, and a copy action. Chat requests return complete responses, so the waiting indicator is not a token-by-token stream. The interface does not offer stop or regenerate actions.

The sidebar lists and searches questions in the current conversation. It is not a saved or cross-conversation history. The active set ID and turns are stored in browser `sessionStorage`, so the same tab can restore them after a reload while the backend set remains active. Starting a new conversation asks for confirmation, then deletes the current set and its conversation from the backend. A fresh upload creates the next active conversation. The interface defaults to dark. Switching themes saves the preference in browser `localStorage`.

The layout supports a collapsible sidebar, a mobile sidebar drawer, and light and dark themes. PDF attachments are accepted through the upload flow. Chat messages cannot attach files separately.

## Ingest a PDF set

Start the API with one worker using the command above, then start the [Weaviate and embedding services](#weaviate-and-embeddings). On first use, Docling and the MiniLM tokenizer need their model files in the project caches or network access to download them.

After an API restart, old set IDs return `404`. Before accepting its first valid upload, the new process clears stale IntelliDoc upload directories and Weaviate collections from interrupted runs. Keep one API process per project data directory and Weaviate instance. If cleanup returns `503`, restore Weaviate if needed and retry the upload.

Upload one or more PDFs in a single request. The default limit is 64 MiB for the entire multipart body. Set `INTELLIDOC_MAX_UPLOAD_BYTES` in the API environment to change it.

```sh
curl -i http://127.0.0.1:8000/api/ingestions \
  -F 'files=@first.pdf;type=application/pdf' \
  -F 'files=@second.pdf;type=application/pdf' \
  -F 'files=@scan.pdf;type=application/pdf'
```

The API returns `202` with a `Location` header. Poll that URL to see each filename, document ID, status, and any replacement guidance. Use the IDs returned by the API in the commands below.

```sh
api=http://127.0.0.1:8000/api/ingestions
curl "$api/$set_id"
curl -X PUT "$api/$set_id/documents/$document_id" \
  -F 'file=@searchable-replacement.pdf;type=application/pdf'
curl "$api/$set_id"
```

Replacement keeps the failed document's ID and leaves its siblings in place. A set becomes `ready` once every document's page-attributed chunks have been indexed. To end the set and remove its index, run `curl -i -X DELETE "$api/$set_id"`. A successful deletion returns `204`.

If DELETE returns `503`, poll the set for `deletion_pending` errors and retry DELETE until cleanup succeeds; new sets and replacements stay blocked meanwhile.

### Standalone PDF extraction

Docling runs its standard PDF pipeline locally on CPU. It downloads the processing weights on first use and caches them for later conversions. From the repository root, substitute your PDF path in the command below. [Docling installation guide](https://docling-project.github.io/docling/getting_started/installation/)

```sh
cd backend
uv run --locked --env-file cache.env docling ../path/to/document.pdf --to md --device cpu --no-ocr --output ../data/extracted
```

## Weaviate and embeddings

Once Docker is ready, start Weaviate and the embedding service from the repository root. Docker downloads both images on first startup.

```sh
docker compose up -d
curl --fail --retry 30 --retry-delay 2 --retry-connrefused http://127.0.0.1:8080/v1/.well-known/ready
```

Weaviate exposes HTTP on port 8080 and gRPC on port 50051. Both bind to loopback for anonymous local access. The embedding service is internal to the Compose network. Run `docker compose stop` to stop both services. The database files persist in `data/weaviate/`.

For an installation that already indexed documents with the previous Compose file, stop Weaviate and copy the contents of its `weaviate_data` volume into an empty `data/weaviate/`, preserving file ownership, before starting this configuration. A fresh installation can start directly.

The ONNX image runs `sentence-transformers/all-MiniLM-L6-v2` on ARM64 or on AMD64 CPUs with AVX2. It produces 384-dimensional embeddings. [Weaviate Transformers embeddings guide](https://docs.weaviate.io/weaviate/model-providers/transformers/embeddings)

The API creates a collection for each accepted set when indexing begins. Its named `content` vector embeds the chunk text. Each object retains its chunk ID, document ID, filename, and contributing page numbers.

## Retrieve passages

After every document in the set reports `ready`, retrieve evidence with a standalone question. The response includes up to 40 source records in hybrid-search order and up to 10 text passages in reranked order. Retrieval does not create a chat turn.

```sh
curl -X POST "http://127.0.0.1:8000/api/ingestions/$set_id/retrieve" \
  -H 'Content-Type: application/json' \
  -d '{"question":"Which form is required and when is it due?"}'
```

The [retrieval design](ROADMAP.md#retrieval-design) combines BM25F and vector search on the named `content` vector, then reranks candidates locally with `cross-encoder/ms-marco-MiniLM-L6-v2` on CPU using the backend's existing Transformers and Torch dependencies. The initial hybrid fusion weights are equal.

The first retrieval returning candidates needs network access to download missing cross-encoder files; subsequent runs use files cached under `local_cache/huggingface` through `backend/cache.env`.

The offline retrieval tests use fakes for the vector search and reranker. The live two-PDF acceptance check requires Weaviate and its embedding service from the Compose setup above, plus the local cross-encoder weights. Upload two searchable PDFs whose supporting passages jointly answer one question, wait for `ready`, then confirm both filenames and page numbers appear in the returned chunks.

## Chat

To use Ollama, set its server address in the terminal where you start the backend. Choose a model already installed on that server that supports structured outputs.

```sh
export OLLAMA_HOST=http://localhost:11434
```

The model defaults to `lc32-3.5-9b:latest`. Set `INTELLIDOC_OLLAMA_MODEL` to choose another installed tag. Restart the backend after changing providers. A nonblank `OLLAMA_HOST` selects Ollama even when an OpenAI key is present. If the Ollama server or model is unavailable, chat returns `503`.

With `OLLAMA_HOST` unset or blank, set both `OPENAI_API_KEY` and `INTELLIDOC_OPENAI_MODEL` for OpenAI. That model must support Structured Outputs in the Responses API. The selected provider receives the question, conversation context, and up to 10 PDF passages per call.

Chat history lasts for the active set. Each successful request adds a complete user and assistant turn. Follow-ups can reuse the previous turn's passages or recall a page cited earlier in the conversation. When a question also needs new evidence, chat searches once and combines relevant earlier passages with fresh results, up to 10 passages per model call. Concurrent chat requests for one set return `409`.

```sh
curl -X POST "http://127.0.0.1:8000/api/ingestions/$set_id/chat" \
  -H 'Content-Type: application/json' \
  -d '{"question":"Which form is required and when is it due?"}'
```

The response groups supported statements in `parts` with citations and lists unanswered items separately. `status` can be `complete`, `partial`, or `insufficient_evidence`. `evidence` reports whether prior passages were reused or a new search was performed. For conflicting versions, the answer cites both and prefers the newest when the documents establish order. Otherwise it presents both findings and the uncertainty.

For example, a partial answer can identify the form while leaving its deadline unanswered.

```json
{
  "status": "partial",
  "parts": [
    {
      "text": "Form A is required.",
      "citations": [
        {
          "chunk_id": "chunk-1",
          "document_id": "document-1",
          "filename": "policy.pdf",
          "pages": [2]
        }
      ]
    }
  ],
  "unanswered": ["The deadline could not be established from the PDFs."],
  "evidence": "searched"
}
```

Deleting the set clears its conversation. Restarting the backend invalidates the set and its history; a new API process starts with no active set.

## Checks

Start in the repository root.

```sh
cd backend
uv run --locked pytest
uv run --locked ruff check .
cd ../frontend
npm run build
```

The backend suite exercises upload, scan replacement, retrieval, cited chat follow-ups, and set cleanup through the FastAPI routes using in-memory service fakes. The live two-PDF check also exercises Docling, Weaviate and its embedding service, and the CPU reranker. Live chat requires access to the configured Ollama or OpenAI model.
