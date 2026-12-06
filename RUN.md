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

## Install dependencies

From the repository root, install the frontend dependencies once.

```sh
npm --prefix frontend ci
```

The backend launcher installs the locked Python dependencies on first start. The CPU environment uses about 1.5 GiB on this Linux system, excluding downloads, caches, Docker images, and model weights. Linux x86-64 NVIDIA hosts can use the [CUDA reranker](#cuda-reranking).

## Configuration

Edit [config.json](config.json) at the project root. The `_comments` section explains each setting and its valid values. The launcher and backend read the same file and skip that section.

| Setting | Values and behavior |
| --- | --- |
| `embeddings_device` | `cpu` or `cuda`. The launcher selects the matching MiniLM container. |
| `reranker_device` | `auto`, `cpu`, or `cuda`. On Linux x86-64, `auto` reuses the separate CUDA environment if present and uses CUDA when PyTorch can access an NVIDIA GPU. `cuda` selects the CUDA packages and requires GPU access. |
| `chat_provider` | `auto`, `ollama`, or `openai`. In `auto`, a nonblank Ollama host selects Ollama. Otherwise the backend selects OpenAI. |
| `ollama_host`, `ollama_model`, `openai_model` | Ollama address and provider model IDs. Explicit Ollama mode defaults to `http://localhost:11434` when the host is blank. |
| `max_upload_bytes` | Maximum size of the entire multipart upload in bytes. Defaults to 64 MiB. |

Keep `OPENAI_API_KEY` in `backend/.env` or the process environment. The launcher loads `backend/cache.env` and then `backend/.env` when present. Existing `OLLAMA_HOST`, `INTELLIDOC_OLLAMA_MODEL`, `INTELLIDOC_OPENAI_MODEL`, and `INTELLIDOC_MAX_UPLOAD_BYTES` environment variables override the corresponding JSON fields.

For local chat, set `chat_provider` to `ollama` and choose an installed model tag in `ollama_model`. Start the Ollama service before sending a question. Use `ollama serve` in another terminal if you manage it manually, and `ollama list` to check the model tag. For OpenAI, set `chat_provider` to `openai`, select `openai_model`, and supply `OPENAI_API_KEY` through the environment.

For GPU embeddings, complete the [one-time NVIDIA Docker setup](#cuda-embeddings), then set `embeddings_device` to `cuda`. Set `reranker_device` to `cuda` to select the GPU PyTorch environment, or use `auto` to reuse it once installed. Set both device fields to `cpu` for a CPU-only run.

Run `python run.py backend --dry-run` or `python run.py services --dry-run` from the repository root to preview the selected startup command. After changing embeddings, run `python run.py services` again and start a fresh PDF set. Apply backend settings by stopping and restarting the API. A backend restart clears the active PDF set and chat history.

## Project storage

Paths below are relative to the repository root. Run uv commands from `backend/` and npm commands from `frontend/` as shown. Load `backend/cache.env` with `--env-file cache.env` on model-aware uv runs so Docling, Hugging Face, and Torch use the project caches.

| Contents | Location |
| --- | --- |
| Weaviate index and database state | `data/weaviate/` |
| Extracted Markdown | `data/extracted/` |
| PDF uploads awaiting processing | `data/ingestions/<set_id>/` |
| Model weights and library caches | `local_cache/huggingface/`, `local_cache/docling/`, `local_cache/torch/`, `local_cache/xdg/` |
| Package downloads | `local_cache/uv/`, `local_cache/npm/` |
| Installed dependencies | `backend/.venv/` (CPU), `local_cache/backend-cuda/` (CUDA), `frontend/node_modules/` |

The repository ignores `data/` and `local_cache/`. Docker Engine manages its own images, container layers, and logs in its host storage. The MiniLM weights ship inside the embedding image.

## Start the whole app

Complete [installation](#install-dependencies) and [configuration](#configuration) first. Start Docker Engine, then run these commands from the repository root to start Weaviate and embeddings in the background. Wait for the readiness check to succeed.

```sh
python run.py services
curl --fail --retry 30 --retry-delay 2 --retry-connrefused http://127.0.0.1:8080/v1/.well-known/ready
```

Start the API from the repository root and leave it running in that terminal.

```sh
python run.py backend
```

In a second terminal, start the frontend from the repository root.

```sh
cd frontend
npm run dev
```

Open <http://127.0.0.1:5173> and upload searchable PDFs. Wait for the set to be ready before asking a question. Check <http://127.0.0.1:8000/api/health> for `{"status":"ok"}` or open <http://127.0.0.1:8000/docs> for the API reference. The frontend proxies `/api` requests to the local backend.

To stop the app, press Ctrl+C in the frontend and API terminals, then run `docker compose stop` from the repository root.

### Frontend workspace

Press Ctrl+K (Cmd+K on macOS) to open and focus question search. Escape clears the search, then closes the sidebar on mobile.

Add searchable PDFs in the chat composer. The interface polls processing status and enables questions after the full set is ready. If a PDF fails, replace it from its document row. On the empty screen, select a suggested question to fill the composer, then edit it before sending. Answers display Markdown, code highlighting, citations by filename and page, unanswered items, and a copy action. Chat requests return complete responses, so the waiting indicator is not a token-by-token stream. The interface does not offer stop or regenerate actions.

The sidebar lists and searches questions in the current conversation. It is not a saved or cross-conversation history. The active set ID and turns are stored in browser `sessionStorage`, so the same tab can restore them after a reload while the backend set remains active. Starting a new conversation asks for confirmation, then deletes the current set and its conversation from the backend. A fresh upload creates the next active conversation. The interface defaults to dark. Switching themes saves the preference in browser `localStorage`.

The layout supports a collapsible sidebar, a mobile sidebar drawer, and light and dark themes. PDF attachments are accepted through the upload flow. Chat messages cannot attach files separately.

## Ingest a PDF set

Start the API and Docker services using the [startup commands](#start-the-whole-app) before uploading. On first use, Docling and the MiniLM tokenizer need their model files in the project caches or network access to download them.

After an API restart, old set IDs return `404`. Before accepting its first valid upload, the new process clears stale IntelliDoc upload directories and Weaviate collections from interrupted runs. Keep one API process per project data directory and Weaviate instance. If cleanup returns `503`, restore Weaviate if needed and retry the upload.

Upload one or more PDFs in a single request. Set `max_upload_bytes` in `config.json` to change the multipart size limit.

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

The [startup command](#start-the-whole-app) starts both services and applies the Compose override when `embeddings_device` is `cuda`. Docker downloads the selected images on first startup.

Weaviate exposes HTTP on port 8080 and gRPC on port 50051. Both bind to loopback for anonymous local access. The embedding service is internal to the Compose network. The database files persist in `data/weaviate/`.

For an installation that already indexed documents with the previous Compose file, stop Weaviate and copy the contents of its `weaviate_data` volume into an empty `data/weaviate/`, preserving file ownership, before starting this configuration. A fresh installation can start directly.

The ONNX image runs `sentence-transformers/all-MiniLM-L6-v2` on ARM64 or on AMD64 CPUs with AVX2. It produces 384-dimensional embeddings. [Weaviate Transformers embeddings guide](https://docs.weaviate.io/weaviate/model-providers/transformers/embeddings)

The API creates a collection for each accepted set when indexing begins. Its named `content` vector embeds the chunk text. Each object retains its chunk ID, document ID, filename, and contributing page numbers.

### CUDA embeddings

On a Linux NVIDIA host, install and configure the NVIDIA Container Toolkit before starting GPU embeddings. On Arch Linux or CachyOS, run these commands in a host terminal. Restarting Docker can interrupt other running containers. [NVIDIA Container Toolkit setup](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html#configuring-docker)

```sh
sudo pacman -S --needed nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Set `embeddings_device` to `cuda` in `config.json` and use the [normal startup commands](#start-the-whole-app). To inspect the CUDA embedding service from the repository root, run `docker compose -f compose.yaml -f compose.cuda.yaml logs embeddings`.

Start a fresh PDF set after changing the embedding service so document and query vectors use the same runtime. Check `nvidia-smi` while indexing PDFs to verify that the embedding process is using the GPU. Weaviate still runs its hybrid index search on the CPU.

## Retrieve passages

After every document in the set reports `ready`, retrieve evidence with a standalone question. The response includes up to 40 source records in hybrid-search order and up to 10 text passages in reranked order. Retrieval does not create a chat turn.

```sh
curl -X POST "http://127.0.0.1:8000/api/ingestions/$set_id/retrieve" \
  -H 'Content-Type: application/json' \
  -d '{"question":"Which form is required and when is it due?"}'
```

The [retrieval design](ROADMAP.md#retrieval-design) combines BM25F and vector search on the named `content` vector, then reranks candidates locally with `cross-encoder/ms-marco-MiniLM-L6-v2` using Transformers and PyTorch. The initial hybrid fusion weights are equal.

The first retrieval returning candidates needs network access to download missing cross-encoder files; subsequent runs use files cached under `local_cache/huggingface` through `backend/cache.env`.

The offline retrieval tests use fakes for the vector search and reranker. The live two-PDF acceptance check requires Weaviate and its embedding service from the Compose setup above, plus the local cross-encoder weights. Upload two searchable PDFs whose supporting passages jointly answer one question, wait for `ready`, then confirm both filenames and page numbers appear in the returned chunks.

### CUDA reranking

On Linux x86-64 with a driver that supports CUDA 13, set `reranker_device` to `cuda` in `config.json`. Stop the current backend before using the [normal startup command](#start-the-whole-app) on the same port. The launcher installs the optional CUDA packages into `local_cache/backend-cuda/` on the first run.

The CUDA PyTorch wheels access the host driver directly. Docker's NVIDIA toolkit is required only for the separate embeddings container.

## Chat

To use Ollama, set `chat_provider` to `ollama`, and set `ollama_host` for a server other than the local default. Choose an installed model that supports structured outputs in `ollama_model`. The model defaults to `lc32-3.5-9b:latest`. If the server or model is unavailable, chat returns `503`.

For a chat `503`, find the backend's `Chat failed` warning with the same set ID as the request URL. The warning gives the turn number, elapsed time, failed step and reason when available. It omits question text, PDF passages and model output. Ollama can return `200` before IntelliDoc checks the answer format and citations. A failed chat turn leaves the active PDF set and successful turns available for a retry.

For OpenAI, select `openai`, set `openai_model`, and supply `OPENAI_API_KEY` through the environment. The model must support Structured Outputs in the Responses API. The selected provider receives the question, conversation context, and up to 10 PDF passages per call.

Chat history lasts for the active set. Each successful request adds a complete user and assistant turn. Follow-ups can reuse the previous turn's passages or recall a page cited earlier in the conversation. When a question also needs new evidence, chat searches once and combines relevant earlier passages with fresh results, up to 10 passages per model call. If the model reports missing evidence without supplying a search query, IntelliDoc searches using the current and previous user questions. The final model call receives the conversation, earlier PDF evidence, and new passages, and its answer goes through citation validation. Concurrent chat requests for one set return `409`.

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

The backend suite exercises upload, scan replacement, retrieval, cited chat follow-ups, and set cleanup through the FastAPI routes using in-memory service fakes. The live two-PDF check also exercises Docling, Weaviate and its embedding service, and the reranker. Live chat requires access to the configured Ollama or OpenAI model.
