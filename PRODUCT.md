# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

IntelliDoc’s first release is for developers evaluating retrieval-augmented generation (RAG). They load a set of PDFs, ask questions that may span files, and check the cited pages to see whether the retrieved evidence supports the answer. They use follow-ups to check whether the conversation carries the right evidence forward.

## Product Purpose

Answer questions across one temporary set of searchable PDFs. A developer can verify each supported claim by filename and page, see which parts remain unanswered, and start a new evaluation with a fresh set.

## Positioning

IntelliDoc searches the active PDFs together and cites evidence at the claim level. A follow-up can reuse earlier PDF passages when they support the whole request. When evidence is missing, the system searches the active set and identifies anything it still cannot establish.

## Operating Context

- The browser interface provides the PDF chat workflow, reports API health, and links to the API documentation. Upload, replacement, retrieval, and chat use the existing backend API.
- A developer uploads one or more searchable PDFs, checks each file’s processing status, replaces a failed file if needed, and starts asking questions when the full set is ready. The standalone retrieval endpoint lets them inspect ranked evidence without adding a chat turn.
- PDF extraction, indexing, search, and reranking run locally. The configured Ollama server or OpenAI model receives the question, conversation context, and selected PDF passages to generate answers.

## Capabilities and Constraints

- One active PDF set and its conversation at a time. Deleting the set clears its index and conversation. Restarting the API invalidates the old set and conversation. The next valid upload triggers cleanup of stale uploads and collections.
- Every file must be indexed before questions are accepted. Scanned PDFs that require OCR need searchable replacements. OCR, user accounts, and saved conversations are outside the first release.
- When applicable sources conflict, cite both and use the newer version if documented dates or revision order establish it. Otherwise present both findings and explain the uncertainty.

## Evidence on Hand

- [API contract](backend/openapi.json) for ingestion, retrieval, and chat.
- [Backend tests](backend/tests/) with cases for upload, replacement, retrieval, cited follow-ups, and cleanup using test doubles.
- [Roadmap](ROADMAP.md) with answer acceptance cases and a proposed evaluation baseline. Evaluation results and query-strategy selection remain open.

## Product Principles

- Make answers verifiable at the source. Keep filenames and page numbers attached to the claims they support.
- Make incomplete evidence visible. Answer supported parts and identify what the PDFs leave unanswered.
- Keep follow-ups grounded in PDF passages. Reuse sufficient evidence and search when a follow-up needs more.
- Keep each evaluation scoped to the active PDF set so a fresh run starts with a clean evidence and conversation context.
