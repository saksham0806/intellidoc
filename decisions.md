# IntelliDoc decisions

## First-release scope

Use one temporary set of searchable PDFs as the combined retrieval context. Keep the active conversation in memory so follow-ups can refer to earlier turns. A failed file blocks questions until a replacement succeeds because answers should draw on the full intended set. Defer OCR, accounts, and user-specific chat history. Persistent workspaces would add identity and retention decisions before the core retrieval workflow has been evaluated.

## Local retrieval and hosted generation

Keep PDF processing, embeddings, and the vector database on the laptop. Reserve the hosted LLM for generating answers from a question and selected passages. A fully hosted pipeline would send documents off-device for indexing. A local generation model would add hardware requirements beyond the project brief.

## Answer generation provider

Use the OpenAI Responses API for the first release to use existing API credits. Select the model through backend configuration. Keep SDK-specific types and calls inside an adapter that implements the application's answer-generation protocol. Calling the SDK directly from the RAG workflow would couple citation handling and tests to OpenAI. A multi-provider framework would add dependencies for providers the release does not use. [OpenAI text generation guide](https://developers.openai.com/api/docs/guides/text)

## PDF extraction

Use Docling's standard PDF pipeline on CPU. It can recover page layout, reading order, and tables for later chunking. The original pypdf setup provided basic text extraction and would require separate layout processing. On Linux and Windows, uv selects the official CPU builds of Torch and Torchvision to avoid installing CUDA for this workload. [Docling installation guide](https://docling-project.github.io/docling/getting_started/installation/)

## Embedding model and serving

Use `sentence-transformers/all-MiniLM-L6-v2` for both document and query embeddings. Weaviate's local ONNX inference image supplies the requested 384-dimensional model on CPU. Loading it through FastEmbed or Sentence Transformers inside FastAPI would also work, but that would give each API worker responsibility for model loading and embedding requests. The local inference service keeps one model choice beside the index. [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [Weaviate Transformers integration](https://docs.weaviate.io/weaviate/model-providers/transformers/embeddings)

## Vector database

Use a single local Weaviate node with its v4 Python client. A process restart preserves the index, and the backend can use the same local vectorizer for indexing and text search. Embedded Qdrant was simpler to start, but the project now requires Weaviate. Weaviate Cloud would move vector storage off the laptop. Anonymous access is scoped to local development with the published ports bound to loopback. [Weaviate Docker guide](https://docs.weaviate.io/deploy/installation-guides/docker-installation)

## Project-owned storage

Bind-mount `./data/weaviate` at the database persistence path so each checkout owns its index and its files are easy to locate for backup. Keep extracted documents under `data/` and reusable downloads under `local_cache/`. The previous named volume placed database files under Docker's host storage. Shared user caches saved space across projects but made downloads harder to account for per checkout. Docker's image storage remains an engine-wide setting shared with other projects.
