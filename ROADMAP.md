# IntelliDoc roadmap

Build a local RAG application that answers questions using one temporary set of searchable PDFs. All PDFs contribute to the same search. A follow-up can refer to earlier turns in the active conversation.

## First release

| Milestone | Work | Acceptance check |
| --- | --- | --- |
| 1. Ingest a PDF set | Accept multiple PDFs through FastAPI. Extract text with Docling on CPU with OCR disabled. Track the source filename and page. Keep questions blocked until every file is ready. | Submit two searchable PDFs and one scan. The response identifies the scan and requests a searchable replacement. Replacing just that file makes the full set available. |
| 2. Retrieve source passages | Chunk the extracted text with page references and index it using local MiniLM embeddings and Weaviate. Search the active set as a whole. | Use two PDFs with complementary facts. A question requiring both facts retrieves both supporting passages with the correct filenames and pages. |
| 3. Answer conversationally | Use earlier turns to interpret follow-ups, retrieve evidence for each question, and have the hosted model answer from those passages. Return citations with the answer. | Ask a follow-up that refers to the previous answer and needs evidence from a different page. Verify the answer and its citations. Ask about an absent fact and verify the response reports insufficient evidence. |
| 4. Verify the temporary data lifecycle | Clear uploaded files, extracted content, index entries, and conversation history when starting a fresh run. Account for stale entries after an interrupted run because the configured Weaviate volume persists. | After a restart, a new run starts empty. After loading different PDFs, a question unique to the old set yields insufficient evidence. |

## Future work

- OCR for scanned PDFs, with the same page-level citation checks.
- User accounts and authentication, with separate access to each user's documents and conversations.
- Saved, user-specific chat history and the ability to reopen previous conversations.

## Generation provider for milestone 3

Ship one production adapter for the OpenAI Responses API using the existing Python SDK dependency. Read the OpenAI model ID from backend configuration.

Use dependency inversion at the point where the RAG workflow needs an answer. Define a one-method Python protocol owned by the application. It takes the question, relevant conversation turns, and retrieved passages with source IDs, and returns answer text with source references in application-owned types. The workflow validates references against the retrieved passages and resolves their filenames and page numbers. The adapter owns SDK calls, response parsing, and translating provider failures. FastAPI wires the adapter into the workflow at startup.

Acceptance check: inject an in-memory fake through the same interface and exercise the normal question endpoint without credentials or network calls. Verify it receives the follow-up context and retrieved passages, and that the endpoint returns the expected answer and citations. A future provider requires one adapter and a change to startup wiring.
