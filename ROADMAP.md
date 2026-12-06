# IntelliDoc roadmap

Build a local RAG application that answers questions using one temporary set of searchable PDFs. All PDFs contribute to the same search. A follow-up can refer to earlier turns in the active conversation.

## First release

| Milestone | Work | Acceptance check |
| --- | --- | --- |
| 1. Ingest a PDF set | Accept multiple PDFs through FastAPI. Extract text with Docling on CPU with OCR disabled. Track the source filename and page. Keep questions blocked until every file is ready. | Submit two searchable PDFs and one scan. The response identifies the scan and requests a searchable replacement. Replacing just that file makes the full set available. |
| 2. Chunk, retrieve, and rerank | Index page-attributed chunks. Run hybrid keyword and vector search across the active PDFs, then rerank the candidates locally. | For a question requiring facts from two PDFs, both supporting passages reach the final context with the correct filenames and pages. |
| 3. Answer conversationally | Reuse prior PDF evidence when it supports the whole follow-up. Search the active PDFs when more evidence is needed. Cite supported claims and identify any unanswered parts. | Verify the search count and citations for two follow-ups, one covered by prior passages and one requiring a new page. Test partial answers and conflicting versions using the cases below. |
| 4. Verify the temporary data lifecycle | Clear uploaded files, extracted content, index entries, and conversation history when starting a fresh run. Account for stale entries after an interrupted run because the configured Weaviate volume persists. | After a restart, a new run starts empty. After loading different PDFs, a question unique to the old set yields insufficient evidence. |
| 5. Evaluate RAG quality | Run Ragas and DeepEval against a shared set of labeled PDF questions and conversations. | Produce a baseline that shows which cases missed required pages, produced unsupported claims, or lost context on a follow-up. |
| 6. Compare query strategies | Evaluate multi-query expansion, decomposition, and HyDE separately against the single-query hybrid baseline. | Report quality, latency, and cost by question type so the project owner can choose a strategy or retain the baseline. |

### Retrieval design

1. **Chunk at ingestion.** Run Docling’s `HybridChunker` on each structured PDF using the MiniLM tokenizer and its effective embedding input limit. Carry the section heading into the indexed text. Keep a chunk ID, document ID, filename, and source page references, including all contributing pages when a chunk spans a page break. Verify that an oversized section splits within the token budget and that its chunks still point to the original pages. [Docling chunking](https://docling-project.github.io/docling/concepts/chunking/)
2. **Check existing evidence.** Resolve follow-up references using the conversation. Reuse earlier PDF passages from the active set if they directly support every requested part, including any date or version constraint. Search when a claim depends on an unsupported chat statement, a new fact, or uncertain recency.
3. **Retrieve a candidate pool when needed.** Use the resolved question for search and reranking. In Weaviate, combine BM25F over chunk text with vector search on the named `content` vector. Search only the active PDF set and return up to 40 chunks from the fused ranking. Start experiments with equal fusion weights. [Weaviate hybrid search](https://docs.weaviate.io/weaviate/search/hybrid)
4. **Rerank before generation.** Use a local CPU cross-encoder to score the query together with each candidate chunk. Pass the top 10 reranked chunks to the configured answer model, or all available candidates if fewer than 10 are returned. Preserve source IDs through reordering. [Sentence Transformers retrieve and rerank](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)

### Answer behavior and acceptance cases

| Case | Expected answer |
| --- | --- |
| The PDF names a required form but gives no deadline, even after search. | Name the form, cite the filename and page beside the claim, and say the deadline could not be established from the PDFs. If no part has support, report insufficient evidence. |
| Two applicable policy versions give different deadlines. | Answer with the newer applicable deadline and cite both versions by filename and page. Use the effective date or explicit revision order in the documents. If their order remains unclear, present both deadlines with citations and flag the uncertainty. |
| A follow-up asks for a shorter restatement of a sourced answer. | Reuse the supporting pages and their citations with zero new searches. If the next turn asks for a deadline those pages do not establish, search before answering. |

### Evaluation baseline

Prepare small test PDFs with reference answers and supporting filename/page pairs. Include a single-PDF lookup, a question requiring facts from two PDFs, a follow-up that depends on the previous turn, and an unanswerable question whose expected response is “insufficient evidence.”

- **Ragas** scores context recall and answer faithfulness on answerable questions. For the two-PDF case, also check that retrieval found both labeled pages and that each fact cites its supporting page.
- **DeepEval** evaluates multi-turn conversations. Check whether each turn used sufficient evidence, whether it reused passages or searched as expected, and whether it resolved the earlier reference. Include the partial-answer and conflicting-version cases above in the labeled evaluation set.

Include an exact identifier lookup and a paraphrased query. Record which labeled pages appear among the 40 hybrid candidates. Compare supporting-page coverage in the top 10 before and after reranking the same pool, and record the added latency. This distinguishes evidence missed during search from evidence dropped by the reranker.

Record per-case results with the dataset version and generation and judge model IDs so later changes can be compared with the baseline. Use OpenAI for model-judged metrics.

### Query strategy experiments

Compare the strategies on the same turns that require fresh retrieval, using the same prior conversation and evidence. The control is one hybrid search using the resolved question. Evaluate reuse-only turns separately.

| Strategy | How retrieval changes | What to test |
| --- | --- | --- |
| Multi-query expansion | Generate several paraphrases or search angles. Run hybrid search for the original query and each variant. Merge ranked lists by chunk ID using reciprocal rank fusion (RRF). | Does it recover a required page when the question and PDF use different terms? Does it preserve exact identifier matches? |
| Decomposition | Split a compound question into sub-queries and retrieve evidence for each. For a dependent hop, use evidence from the earlier search to form the next query. Combine and deduplicate the passages for one answer to the original question. | For a question asking which forms are required and when each is due, do the supporting pages for both parts reach the final context? |
| HyDE (hypothetical document embeddings) | Generate a short hypothetical answer and embed it locally with MiniLM for the vector search. Keep the resolved question for BM25F. Rerank and cite retrieved PDF chunks only. | Does the hypothetical answer improve page coverage for paraphrases? When the PDFs lack the answer, does the system still report insufficient evidence? |

For each strategy, cap the merged pool at **40 unique chunks per user question** and rerank against the same resolved question. Pass up to **10 source chunks** to the same answer model. Compare supporting-page coverage at 40 and 10, Ragas and DeepEval results, end-to-end latency, and OpenAI token cost per question (including strategy calls). Record the number of generated variants or sub-queries so their extra work is visible. Strategy selection follows evaluation.

## Future work

- OCR for scanned PDFs, with the same page-level citation checks.
- Extract mathematical formulas from research PDFs and preserve their notation in retrieved passages. Verify with a paper that currently yields `formula-not-decoded` by asking for an equation and checking that the answer reproduces the full notation and cites the correct page.
- User accounts and authentication, with separate access to each user's documents and conversations.
- Saved, user-specific chat history and the ability to reopen previous conversations.

## Generation provider for milestone 3

Select the Ollama chat adapter when the backend has an `OLLAMA_HOST` address. Otherwise use the OpenAI Responses adapter. Read the model ID from the selected provider's backend configuration.

Use dependency inversion at the point where the RAG workflow needs an answer. Define a one-method Python protocol owned by the application. It takes the question, relevant conversation turns, and retrieved passages with source IDs, and returns answer text with source references in application-owned types. The workflow validates references against the retrieved passages and resolves their filenames and page numbers. The adapter owns SDK calls, response parsing, and translating provider failures. FastAPI wires the adapter into the workflow at startup.

Acceptance check: inject an in-memory fake through the same interface and exercise the normal question endpoint without credentials or network calls. Verify it receives the follow-up context and retrieved passages, and that the endpoint returns the expected answer and citations. A future provider requires one adapter and a change to startup wiring.
