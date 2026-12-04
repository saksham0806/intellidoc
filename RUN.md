# IntelliDoc

The project currently provides a FastAPI health endpoint and a React frontend. PDF ingestion, retrieval, and question answering are not implemented yet.

See the [project roadmap](ROADMAP.md) for the planned multi-PDF RAG workflow and its acceptance checks.

## Requirements

- Python 3.12–3.14 and [uv](https://docs.astral.sh/uv/)
- Node.js 22.12 or newer in the 22.x series, and npm
- Docker Engine with the Compose plugin when you are ready to run vector search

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

The frontend is at <http://127.0.0.1:5173>, API documentation is at <http://127.0.0.1:8000/docs>, and the health endpoint is at <http://127.0.0.1:8000/api/health>. The frontend checks the endpoint when it loads. Reload it after starting the API.

## PDF extraction

Docling runs its standard PDF pipeline locally on CPU. It downloads the processing weights on first use and caches them for later conversions. From the repository root, substitute your PDF path in the command below. [Docling installation guide](https://docling-project.github.io/docling/getting_started/installation/)

```sh
cd backend
uv run --locked --env-file cache.env docling ../path/to/document.pdf --to md --device cpu --output ../data/extracted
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

From `backend/`, create the `Documents` collection and configure its `content` vector to embed the `text` property.

```sh
uv run --locked python -c '
import weaviate
from weaviate.classes.config import Configure, DataType, Property

with weaviate.connect_to_local() as client:
    if not client.collections.exists("Documents"):
        client.collections.create(
            name="Documents",
            properties=[Property(name="text", data_type=DataType.TEXT)],
            vector_config=Configure.Vectors.text2vec_transformers(
                name="content",
                source_properties=["text"],
                vectorize_collection_name=False,
            ),
        )
'
```

Indexing and text queries on `content` will use the same local model. In the planned generation step, the backend will send the question, relevant conversation context, and selected passages to OpenAI. The OpenAI model will be configurable.

## Checks

Start in the repository root.

```sh
cd backend
uv run --locked pytest
uv run --locked ruff check .
cd ../frontend
npm run build
```
