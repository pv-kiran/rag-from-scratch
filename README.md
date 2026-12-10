# Ask the Docs

## RAG

Retrieval-augmented generation (RAG) gives a language model relevant source material when answering a question. Its inputs are a question and retrieved context; its output is an answer grounded in that context. The key idea is to retrieve useful information before generating an answer. Retrieval and generation are not implemented yet.

## LangChain

LangChain provides reusable components for building language model applications. Inputs and outputs depend on the component; in this project, `@langchain/core` supplies the `Document` type used to represent text and metadata. The key takeaway is to pass data between steps in a consistent structure.

## Phase 1: Document Ingestion

Document ingestion reads source files for later processing. Its input is a documentation directory containing Markdown or MDX files; its output is `LoadedFile` objects with each relative path and UTF-8 content. The loader searches nested directories, sorts paths for repeatable results, and returns an empty list when no matching files exist.

## Phase 2: LangChain Documents

This phase converts each `LoadedFile` into a LangChain `Document`. The input is the raw file list; the output is one Document per file, with unchanged text in `pageContent` and the relative path in `metadata.source`. Documents provide a standard text-and-metadata shape for later RAG steps.

## Phase 3A: Dataset Preparation

Dataset preparation selects source documents for later processing. Its input is a focused list of pages from one upstream snapshot; its output is a local MDX corpus and a manifest recording the source, version, commit, selection, count, and license note. Pinning a commit makes the dataset reproducible. The Tailwind documentation is not open-source licensed, so the corpus stays local and Git-ignored for this educational project. Raw MDX retains app-specific imports, JSX components, and code examples that later chunking must account for.

## Phase 3B: Heading-Based Chunking

Chunking divides large Documents into smaller text sections for later retrieval. This phase splits at Markdown ATX headings outside backtick and tilde code fences. A heading stack builds each chunk's `headingPath`; chunks preserve source metadata and exact content, and add a per-document `chunkIndex`. The custom splitter does not impose size limits or overlap, so long sections can remain large and raw MDX/JSX can add retrieval noise.

On the local Tailwind dataset, 56 Documents produce 563 chunks; 215 chunks exceed 1,000 characters and the largest is 44,542 characters. Tests also verify exact content reconstruction for every dataset Document.

## Phase 3C: Hybrid Recursive Chunking

Hybrid chunking keeps heading-based sections intact when they fit and recursively splits only oversized sections. LangChain's `RecursiveCharacterTextSplitter` prefers paragraph breaks, then line breaks, spaces and characters. Each final Document retains its source, title, heading path and original section index, plus zero-based `partIndex` and `partCount`. A 1,000-character limit and 150-character overlap are configurable defaults. On the local corpus, 56 Documents become 563 heading chunks, of which 215 require splitting, producing 1,246 final chunks (0 over the limit). Recursive output totals 691,147 characters versus 663,456 before splitting. Small sections pass through exactly; recursive splitting trims some boundary whitespace and its measured adjacent suffix/prefix overlap varies (0â€“148 characters; 343 of 683 part pairs had no exact boundary match). Adjacent parts therefore should not be concatenated as exact source reconstruction. MDX components and fenced examples remain raw text, and long code blocks may be divided.

## Phase 3D: Chunking Experiments

Controlled experiments reuse the same Documents and heading sections while changing chunk size or overlap. The table compares observed character-based output; it does not measure retrieval accuracy.

| Config | Size / overlap | Sections split | Final chunks | Average / median length | Output chars (net change) | Avg. exact boundary match | Pairs with no match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 500 / 75 | 324 | 2,122 | 321.18 / 378.5 | 681,537 (+18,081) | 14.93 | 945 / 1,559 (60.62%) |
| B | 1,000 / 150 | 215 | 1,246 | 554.69 / 554.5 | 691,147 (+27,691) | 42.44 | 343 / 683 (50.22%) |
| C | 1,500 / 225 | 115 | 950 | 730.06 / 662.5 | 693,558 (+30,102) | 79.54 | 183 / 387 (47.29%) |
| D | 1,000 / 0 | 215 | 1,214 | 543.12 / 542.5 | 659,351 (-4,105) | 0.04 | 647 / 651 (99.39%) |

Larger size settings produced fewer, longer chunks. Comparing B with D isolates overlap at the same size: B produced 32 more chunks and 31,796 more output characters. Boundary matches are longest exact suffix/prefix strings in adjacent parts, averaged with zero matches included; they do not prove shared source offsets. D had four such matches despite zero configured overlap, which can happen coincidentally. Heading-only and fragmented-code counts are heuristics; the experiment flagged 63 heading-only chunks in each configuration and many possible fragmented MDX/code chunks. These measurements support inspection of chunking trade-offs, not a choice of best retrieval configuration.

All four configurations stayed within their size limits. The heuristic flagged 978, 573, 353 and 549 fragmented-code/MDX candidates for A through D; these counts help select examples for manual review, not score content quality. A one-character `}` part also remained in the largest reference section.

## Phase 4A: Embeddings

An embedding model maps each text input to a numerical vector. Unlike a generative language model, it represents text rather than writing an answer. LangChain's provider integration exposes `embedDocuments()` for a list of source texts and `embedQuery()` for one query; this experiment uses Google's `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY` tasks with `gemini-embedding-001` and 3,072 dimensions. Vector dimensions give the vector's length, and magnitude is its Euclidean norm.

Configure `GOOGLE_API_KEY` in a local `.env` file (never commit it). `.env.example` shows the empty setting. Run `npm run experiment:embeddings` to embed only five built-in sample texts and one query. Tests use local vectors and do not call the API.

One live run returned five document vectors for five texts and one query vector, each with 3,072 finite values and consistent dimensions. All six magnitudes were approximately 1 (reported as 1.000000). For unit-length vectors, cosine similarity equals their dot product; this phase does not calculate similarity. Document embedding took 2,504.83 ms and query embedding took 475.08 ms in this single run; these are observations, not general performance guarantees. The first eight values were:

| Input | First eight vector values |
| --- | --- |
| Tailwind CSS grid layout | `[-0.018446906, -0.002705746, -0.014912554, -0.09322369, -0.004701685, 0.013854688, -0.005838401, -0.004203882]` |
| Create three equal columns | `[-0.013737525, 0.0012083224, 0.0139137, -0.058733277, -0.0026888077, 0.010330701, 0.020900862, -0.0033801848]` |
| Change the font size | `[0.0164718, -0.013440909, 0.008508129, -0.0707843, -0.011066004, 0.0189921, -0.008148812, 0.013630214]` |
| Use responsive breakpoints | `[0.00076260685, -0.0028349904, -0.005688152, -0.089751594, 0.0050018188, 0.014408049, 0.00087308086, -0.009435887]` |
| Center elements using flexbox | `[-0.010776848, -0.008470254, 0.006702442, -0.07502499, 0.0054757884, 0.021714713, 0.007541456, -0.019961454]` |
| How can I arrange elements in columns? | `[-0.007888706, -0.009205813, 0.017365409, -0.05755307, -0.015319826, 0.020857172, -0.017886864, -0.0047483486]` |

These values are provider outputs from one run; this phase does not compare semantic similarity or evaluate retrieval quality.

## Phase 4B: Similarity and Brute-Force Search

The dot product combines corresponding vector components; its value depends on vector magnitudes. Cosine similarity divides the dot product by both vector magnitudes, so it compares direction and supports vectors that are not normalized. For unit-length vectors, cosine similarity equals the dot product. Euclidean distance measures straight-line distance and ranks closer vectors first. These metrics require compatible vector dimensions; cosine similarity is undefined for a zero vector.

Top-K search scores each query against every document vector, sorts the scores, and returns the first K results. This brute-force approach is useful for a small dataset, while its work grows with the number of documents and vector dimensions. Similarity scores are not probabilities or answer-quality estimates. An unrelated query still receives a ranking; this experiment does not use a threshold to detect out-of-domain questions.

Run `npm run experiment:similarity` to generate the five document embeddings once and reuse them for four query embeddings. Automated tests use local vectors only. In one live run, document embedding took 1,000.15 ms. All three metric rankings agreed for every query, and no score pairs fell within the 1e-9 near-tie tolerance. The near-unit vectors measured in Phase 4A explain the cosine/dot agreement; their maximum score difference here was 3.430e-8.

| Query | Top-1 | Top-3 | Ranking (cosine, dot, Euclidean) | Query embed / local rank (ms) | Max cosine-dot difference |
| --- | --- | --- | --- | ---: | ---: |
| Columns | Create three equal columns | Create three equal columns; Center elements using flexbox; Tailwind CSS grid layout | 2 > 5 > 1 > 4 > 3 | 458.88 / 3.04 | 2.548e-8 |
| Text size | Change the font size | Change the font size; Use responsive breakpoints; Create three equal columns | 3 > 4 > 2 > 5 > 1 | 443.79 / 1.90 | 3.139e-8 |
| Mobile layouts | Use responsive breakpoints | Use responsive breakpoints; Tailwind CSS grid layout; Change the font size | 4 > 1 > 3 > 2 > 5 | 425.43 / 2.74 | 3.430e-8 |
| Japan capital | Change the font size | Change the font size; Use responsive breakpoints; Center elements using flexbox | 3 > 4 > 5 > 2 > 1 | 474.37 / 2.36 | 2.234e-8 |

The first three queries ranked the expected sample text first. None of the five samples answers the Japan question, but brute-force search still returns a ranked list. Similarity scores are not probabilities or guarantees of answer correctness. One small experiment cannot establish a reliable relevance threshold, and this experiment uses none. The measured API and local times are from a single run, not performance guarantees.

## Phase 4C.1: Document Embedding Service

The document embedding service injects a provider that maps document text to vectors. It validates the full input before API calls, then embeds configurable batches sequentially (default size 20) using unchanged `pageContent`. Each fully validated batch is associated with its original `Document`; `EmbeddedDocument` retains that object reference, preserving identity but not guaranteeing deep immutability. Expected dimensions are configurable (3,072 for the current Gemini setup); vectors must have matching count and dimensions, finite values, and non-zero magnitude. Optional progress is reported after each valid batch; empty input emits no progress, and callback or provider failures stop processing without returning partial results.

Batching here is application-level: sequential service batches do not guarantee sequential work inside a provider for larger batches. In the installed `@langchain/google-genai` 2.3.9 implementation, `embedDocuments()` splits inputs into groups of 100 and sends those groups through `Promise.allSettled`; rejected groups become empty vectors for service validation. Its `@langchain/core` 1.5.3 `AsyncCaller` defaults to six retries and unbounded concurrency. Because handled subrequest failures may be converted to empty vectors before reaching that retry wrapper, it is uncertain which provider failures are retried; these are version-specific findings. This service adds no retries, caching, persistence or rate limiting.

## Phase 4C.2: Controlled Embedding Integration

The offline integration command, `npm run experiment:document-embedding`, runs the full local file-to-chunk pipeline and injects a deterministic four-dimensional fake provider. Fake vectors are text-dependent test values, may collide, and are not semantic embeddings. The offline command does not import or initialize Gemini and makes no external calls. It verifies manifest file selection, document-vector association and service progress. The pinned dataset run verified 56 files, 56 Documents, 563 heading chunks, 1,246 final chunks and 1,246 associated four-dimensional fake vectors. It processed 63 sequential application batches (62 batches of 20, then 6), verified all 63 progress events, and completed in 62.41 ms in this run. Timing varies by machine and run.

The separate `npm run experiment:document-embedding:live` command is restricted to four original synthetic Markdown fixtures about layout, responsiveness and typography. It checks the fixture allowlist and exactly 12 chunks before constructing the Gemini client. It never loads the Tailwind corpus. The live mode uses `gemini-embedding-001`, `RETRIEVAL_DOCUMENT`, 3,072 dimensions and application batches of 5, 5 and 2. One authorized live run completed: 4 files, 4 Documents, 12 heading chunks and 12 final chunks produced 12 vectors of 3,072 dimensions. The three service-level application batches were 5, 5 and 2; validated progress reached 5/12, 10/12 and 12/12. Finite values, non-zero magnitudes, original document order and identity, metadata identity and positional content association passed checks. These checks establish pipeline association, not semantic correctness. Batch elapsed times were 1,296.77 ms, 915.27 ms and 652.43 ms; total service embedding time was 2,864.51 ms. End-to-end preparation time was not measured separately. Timings are from one run, not a benchmark. These are three application calls; underlying HTTP attempts and provider retries were not instrumented, and batch times are not individual request timings. No complete vectors or document text were printed or persisted.

Application batches are separate from Google's discounted Batch API; this integration uses standard embedding requests. Google currently lists `gemini-embedding-001` standard input as free on the eligible free tier or $0.15 per million input tokens on the paid tier. Google lists free-tier input as eligible for product improvement and human review; paid-tier prompts are not used to improve products, though limited safety logging applies. Only synthetic text is sent in live mode. [Pricing](https://ai.google.dev/gemini-api/docs/pricing); [Gemini API terms and data use](https://ai.google.dev/gemini-api/terms)

Rate limits include requests per minute, input tokens per minute and requests per day; they vary by model, project and account tier. Check the active project limits in AI Studio rather than assuming a quota. The service has no persistent storage, rate limiter or custom retry behavior. [Rate limits](https://ai.google.dev/gemini-api/docs/rate-limits)

## Phase 5A: Memory Vector Store

A `VectorStore` abstraction accepts Documents and an embedding provider, then stores text/vector associations for later operations. A vector store is a component interface; it may be backed by memory or a database. `MemoryVectorStore` from `@langchain/classic` 1.0.63 keeps records in process memory and uses exact linear cosine comparisons by default. Its contents are ephemeral, so it is useful for learning and small demos rather than durable storage.

The injected provider implements `EmbeddingsInterface` (`embedDocuments()` and `embedQuery()`). `fromDocuments()` creates a store and embeds its Documents; `addDocuments()` embeds Documents into an existing store; `addVectors()` accepts precomputed vectors paired to Documents by array position and skips embedding. That makes `addVectors()` suitable for the existing document embedding service output. The experiment used `memoryVectors` to inspect stored content, vectors and metadata; this public property is specific to `MemoryVectorStore` and must not become a dependency of the general RAG architecture. Checks compare values and order without assuming stored Document object identity.

| Experiment | Stored records | `embedDocuments()` calls | `embedQuery()` calls | Texts processed |
| --- | ---: | ---: | ---: | ---: |
| Empty store | 0 | 0 | 0 | 0 |
| `fromDocuments()` | 3 | 1 | 0 | 3 |
| `addDocuments()` | 3 | 1 | 0 | 3 |
| `addVectors()` | 3 | 0 | 0 | 0 |
| Same `addDocuments()` input inserted twice | 6 | 2 | 0 | 6 |

All three synthetic records retained their expected content, metadata, input order and positional three-dimensional test vectors. Repeated insertion appends duplicate records, so insertion is not idempotent. Fake vectors are fixed fixtures, not semantic embeddings. The installed implementation does not validate vector/document counts or dimensions in `addVectors()`; callers must provide aligned vectors and documents. An optional stored `id` field does not provide ID-based deduplication or deletion. This phase does not add production validation, persistence, a database or search behavior.

`@langchain/classic@1.0.63` is the only new direct dependency and is compatible with the existing `@langchain/core@1.5.3`. It declares eight runtime dependencies, including `@langchain/openai` and `@langchain/textsplitters`; the experiment calls neither integration. Run it offline with `npm run experiment:vector-store`.

## Phase 5B: Vector Similarity Search

Text-based `similaritySearch()` embeds a query and returns Documents; `similaritySearchWithScore()` embeds it and returns Document/score pairs. `similaritySearchVectorWithScore()` accepts a vector directly and returns the same pairs without embedding a query. In `@langchain/core@1.5.3`, both text methods default to K=4. Each text invocation makes one `embedQuery()` call, including on an empty store; vector search makes none. Scores are cosine similarity (higher first), not probabilities or measures of actual relevance.

MemoryVectorStore filters Documents with an implementation-specific predicate before ranking and Top-K. Filtering therefore can return a lower-ranked eligible record that would be absent from unfiltered Top-K. Metadata filtering does not replace authorization. The installed implementation does not validate K: K=0 returns 0, K=-1 returns all but the last candidate, K=1.5 returns 1, NaN returns 0 and Infinity returns all candidates. These are observed JavaScript slice behaviors, not recommended inputs. K=5 on three records returns three; empty searches return none. Similarity ties have no documented ordering guarantee, so comparisons check full tied membership/scores and require only a strictly higher score to remain at a tied Top-K boundary.

Run `npm run experiment:vector-search` for the deterministic synthetic experiment. For the grid query, the three methods returned `grid-layout > flexbox-layout > typography`; each text call embedded once, vector search did not embed, and no search embedded documents. Default K returned all three records. Category filters returned two layout records, one typography record and no records for a missing category. Excluding the highest-scoring grid record before K=2 returned flexbox and typography, confirming filtering precedes Top-K. An empty store returned no documents while the two text methods still made two query embedding calls.

The manual Phase 4B cosine implementation and MemoryVectorStore agreed on all four query rankings. Rankings and manual scores were: grid query: grid 0.999578610238, flexbox 0.972329088305, typography 0.255813953488; flexbox query: flexbox 0.993786211010, grid 0.956521739130, typography 0.428390832959; typography query: typography 0.999578610238, flexbox 0.443381540297, grid 0.289855072464; unrelated query: typography -0.747087367638, grid -0.764552851543, flexbox -0.879882690128. Maximum absolute score differences were 3.331e-16 (grid), 1.110e-16 (flexbox), 5.551e-17 (typography) and 3.331e-16 (unrelated), all within 1e-9; there were no discrepancies. Rankings also remained unchanged when insertion order was reversed for the non-tied grid fixture. The unrelated query returned all three records with negative scores. Nearest-neighbor search still returns a ranking without a threshold.

All vectors are fixed synthetic fixtures, not semantic embeddings. The experiment demonstrates API and score mechanics only; it does not establish real semantic retrieval quality. MemoryVectorStore is ephemeral and linear. Its score ties and filter syntax/order should not be assumed for other stores. No retriever, persistence, LLM or external provider is used.

## Phase 5C.1: Knowledge Base Initialization

`initializeKnowledgeBase(directory, options)` composes the existing file loader, Document transformer, heading splitter, recursive splitter, batched document embedding service and `MemoryVectorStore.addVectors()`. This ingestion path embeds chunks once, validates and associates each vector with its Document, then submits the pairs to a fresh in-memory store. Querying is a separate path: an injected query provider supplies query vectors through MemoryVectorStore. The service does not initialize Gemini or embed queries during ingestion.

The document provider uses the existing narrow `EmbeddingProvider`; the separate query provider must implement the installed LangChain `EmbeddingsInterface<number[]>`. Callers must ensure both providers use compatible embedding spaces and dimensions. Matching dimensions alone do not establish compatible spaces. Existing 1,000-character/150-overlap chunking defaults and the embedding service's batch size default remain in effect; optional splitter and batch settings pass through to those components.

Initialization fails for directories with no Markdown/MDX files, datasets with no usable chunks, or existing embedding-service validation/provider errors. A store is returned only after ingestion and `addVectors()` complete. Each call creates an independent, ephemeral store. Statistics report loaded files, source documents, heading sections, final chunks, embedded documents and submitted vectors; submitted vector counts are not independent verification of stored records.

Offline integration tests use temporary original Markdown/MDX fixtures and deterministic fake providers. The successful fixture run loaded 2 files into 2 Documents, 2 heading sections and 2 chunks, embedded 2 chunks in one provider call, and submitted 2 vector/Document pairs. Initialization made no query-provider calls; two subsequent searches made two query calls and no additional document calls. Tests also cover independent stores, optional configuration, public search ordering and metadata, empty/whitespace inputs, loader failures and embedding failures. The seven focused tests pass without external calls or Tailwind corpus input. The existing full test suite includes separate local corpus-dependent tests; no corpus contents are sent externally.

## Phase 5C.2: Complete Knowledge Base Experiments

`npm run experiment:knowledge-base` runs the pinned corpus through `initializeKnowledgeBase()` with deterministic four-dimensional fake providers. On the verified local dataset, it loaded 56 files and Documents, produced 563 heading sections and 1,246 final chunks, embedded 1,246 Documents, submitted 1,246 vectors and independently verified 1,246 `MemoryVectorStore` records. Document embedding used 63 application calls (62 batches of 20, then 6). Initialization used no query calls; four Top-5 searches made four query calls and no additional document calls. All four searches returned five records and agreed with the existing manual cosine rankings and scores within 1e-9; the largest observed absolute score difference was 5.551e-16. Initialization took 58.98 ms in the recorded run; search times were 2.50, 1.68, 0.74 and 0.39 ms. Timings vary by run. Fake-vector rankings validate plumbing only and do not indicate semantic relevance.

The live experiment uses Decorator-style guarded providers around the Gemini document and query providers. Before forwarding any document batch, the guard checks exact text, expected order and batch length against the fixed preflight sequence. It also rechecks the exact four-file allowlist and pinned SHA-256 hashes of raw fixture bytes before each provider call. The five approved query strings are allowlisted; the query provider rejects document embedding. Successful document application batches must be 5, 5 and 2 for exactly 12 preapproved chunks. Application-level calls are not HTTP request or retry counts. If a later request fails, previously approved requests already sent cannot be undone.

SHA-256 protects the reviewed fixture bytes against accidental or unapproved edits. There remains a time-of-check to time-of-use race if files change immediately after a guard check; per-batch text matching prevents changed chunk text from being forwarded, and the next preflight rejects changed files before another batch. The live experiment was attempted twice and failed with a generic sanitized error. Neither attempt confirmed ingestion, completed provider calls, or retrieval results; no live result is reported as complete.

The API review on 2026-12-09 found `gemini-embedding-001` still available for text-only embeddings. Google lists standard input as free on eligible free-tier use and $0.15 per million tokens on paid-tier use. Unpaid-service content may be used to improve products and reviewed by humans; paid-service prompts are not used for product improvement but have limited safety/security logging. RPM, TPM and RPD limits vary by project/model/tier, so check the active project's limits in AI Studio before live execution. Only the four synthetic fixture files and five fixed questions are intended for that run. [Embeddings](https://ai.google.dev/gemini-api/docs/embeddings), [pricing](https://ai.google.dev/gemini-api/docs/pricing), [rate limits](https://ai.google.dev/gemini-api/docs/rate-limits), [Gemini API terms](https://ai.google.dev/gemini-api/terms).

## Phase 5C.3: Safe Diagnostics

An environment variable is process configuration; a `.env` file is only read when the runtime or a loader is explicitly configured to read it. The live knowledge base command now uses Node's `--env-file-if-exists=.env` option, and reports a fixed configuration-error category when the API key is missing or empty. Environment files remain local and must never be committed.

Failures are classified from trusted structured properties only: configuration error, authentication, permission, invalid request, rate limit or quota, provider unavailable, network failure, guard rejection, invalid provider response, or unknown. Diagnostics include a fixed execution stage, validated numeric HTTP status when directly available, completed stages, elapsed time, provider counters, and known batch/query indexes. Batch and query indexes are one-based. Attempted means the guard was entered; forwarded means the guarded provider call began; fulfilled means its promise resolved; validated means the embedding service accepted the returned vectors. Fulfilled calls are not HTTP-success counts, and application calls do not reveal SDK retries or HTTP request totals. A 429 status cannot distinguish rate limit from quota. Counts use zero when known and `null` when unavailable. Output is assembled from approved fields; error messages, objects, bodies and vectors are omitted.

This provides basic experiment observability while retaining uncertainty. The Google embedding integration can turn rejected document batch requests into empty vectors, after which the embedding service reports an invalid provider response without the original status. The causes of the two earlier live failures remain unconfirmed. The live command's missing environment-file loading was fixed, and two later authorized runs completed successfully. Offline fake-provider tests cover safe classification, counters, status validation, failure stages and secret suppression. No new dependency was added.

The latest successful synthetic-only live run used `gemini-embedding-001`, 3,072 dimensions, `RETRIEVAL_DOCUMENT`/`RETRIEVAL_QUERY`, batch size 5 and Top-3. It loaded 4 files into 4 Documents, 12 heading sections and 12 chunks; 12 embeddings were validated at 3,072 dimensions, and 12 vectors were submitted. Initialization took 2,497.18 ms. The document guard recorded 3 attempted, 3 forwarded and 3 fulfilled provider calls. Searches recorded 5 attempted, 5 forwarded and 5 fulfilled query-provider calls, with no additional document embedding calls. Average search duration was 439.47 ms. These are application-level promise counts, not HTTP request or SDK retry counts. The completed run did not independently inspect `memoryVectors`, so the stored-record count was not independently verified.

| Question | Expected source / rank | Top-3 source · heading metadata · similarity score | Search |
| --- | --- | --- | ---: |
| How can I arrange elements in columns that share available space? | `grid-layout.md` / 1 | `grid-layout.md` · Choosing track sizes · 0.69701088; `flex-layout.md` · Distributing available space · 0.69683879; `grid-layout.md` · Placing items across tracks · 0.69373845 | 444.97 ms |
| How can I center items using flexbox? | `flex-layout.md` / 1 | `flex-layout.md` · Creating a flex row · 0.69870463; `flex-layout.md` · Distributing available space · 0.67588548; `flex-layout.md` · Allowing items to wrap · 0.66163906 | 425.06 ms |
| How should a layout adapt on a smaller screen? | `responsive-layout.md` / 1 | `responsive-layout.md` · Choosing breakpoint conditions · 0.76675046; `responsive-layout.md` · Starting with a narrow viewport · 0.76533344; `typography.md` · Adjusting text for small screens · 0.74202104 | 434.50 ms |
| How should text size adapt on a small screen? | `typography.md` / 1 | `typography.md` · Adjusting text for small screens · 0.75995360; `typography.md` · Establishing a type scale · 0.70514244; `responsive-layout.md` · Choosing breakpoint conditions · 0.70409517 | 437.67 ms |
| What is the capital of Japan? | No expected source | `typography.md` · Establishing a type scale · 0.52831887; `flex-layout.md` · Distributing available space · 0.51934239; `typography.md` · Setting readable line length · 0.51916810 | 455.16 ms |

For the four answerable questions, expected-source Hit@1 was 4/4, Hit@3 was 4/4 and mean reciprocal rank was 1.0. Hit@K counts questions whose expected source filename appears among the first K results; reciprocal rank uses the first expected-source position. These are source-level measures: Top-3 returns chunks, so multiple results may come from one file, and a matching filename does not establish that the best supporting chunk was retrieved or that it answers the question. Related topics can overlap: the grid question ranked both grid and flex chunks at the top, with scores 0.69701088 and 0.69683879. Top-K always returns the nearest available chunks and does not establish relevance. The unrelated Japan query also returned three nearest neighbors; no threshold was used. These five queries over four synthetic files are not comprehensive retrieval accuracy evidence or a general relevance guarantee.

Ingestion embeds and stores document chunks once; retrieval embeds each question with `RETRIEVAL_QUERY` and searches the stored vectors rather than re-embedding documents. The experiment demonstrates that pipeline separation and observed ranking behavior, but its small synthetic evaluation cannot establish retrieval quality for a broader corpus.

## Phase 6A: First Retriever Experiment

A LangChain retriever is a Runnable interface for fetching Documents from a data source. `BaseRetriever` provides `invoke(question)`, while `VectorStoreRetriever` connects that interface to a vector store. `MemoryVectorStore.asRetriever({ k, filter })` constructs the adapter; creation does not embed anything. Each invocation calls the vector store's text similarity search, which embeds the query once and returns Documents. The installed `VectorStoreRetriever` default is K=4; this is explicitly verified from its configuration, although the three-record fixture can return at most three Documents. A metadata predicate filters eligible Documents before ranking and Top-K in this implementation.

Run `npm run experiment:retriever` to compare retriever invocation with direct `similaritySearch()` over the same `addVectors()`-populated store and deterministic natural-language-to-vector mapping. The grid question returned `grid-layout > flexbox-layout > typography` through both paths, with identical record IDs, content and metadata. A separate `similaritySearchWithScore()` reference returned cosine scores 0.999578610238, 0.972329088305 and 0.255813953488; standard retriever results are Documents only and carry no score. K=1, 2, 3 and 5 returned 1, 2, 3 and 3 records; default K was 4 and returned the store's three available records. The K=1 typography filter returned typography even though grid was the top unfiltered match, demonstrating filter-before-Top-K behavior.

Creation made zero embedding calls. Each text search or invocation made one query embedding call; repeated invocations and multiple retrievers reused the stored document vectors, with no document embedding calls or duplicate insertion. An empty-store retriever returned no Documents but still embedded its query once. The unrelated query returned three nearest Documents despite being unrelated. A deterministic query-provider error propagated from `invoke()` unchanged with one application-level query call and no application retry; this count does not measure HTTP retries inside a provider SDK. At this Phase 6A revision, MemoryVectorStore MMR support was identified from the installed package but left untested; the separate Phase 6B experiment below covers it.

These fixed vectors and query mappings demonstrate API behavior, not semantic retrieval quality. Nearest-neighbor results always rank available records; no relevance threshold is applied. Filtering behavior and score exposure are vector-store-specific, and a retriever's Documents-only output should not be mistaken for scored search output.

## Phase 6B: Maximum Marginal Relevance

Ordinary similarity Top-K can return near-duplicate passages when several high-ranking vectors are close to one another. MemoryVectorStore's MMR retriever first forms a query-similarity candidate pool of `fetchK` documents, then greedily selects the first highest-query-similarity document and continues by maximizing `lambda × query cosine − (1 − lambda) × maximum cosine to an already selected document`. `k` controls the final result count, `fetchK` limits which documents can be selected, and `lambda` trades off query relevance against redundancy. Filtering happens before candidate ranking and the `fetchK` limit in this installed store.

Run `npm run experiment:mmr` for the offline eight-document synthetic fixture. Similarity K=3 selected three grid-column documents (average query cosine **0.967050**, average pairwise cosine **0.996631**, relevant topic coverage **1/3**). MMR K=3, fetchK=8, lambda=0.5 selected `grid-template-columns > responsive-breakpoints > grid-gap` (average query cosine **0.870952**, average pairwise cosine **0.781918**, relevant coverage **3/3**). These examples illustrate the trade-off: lambda=0.75 and 1 selected the same redundant grid set, while lambda=0 and 0.25 selected the unrelated font-weight record. Lambda=0.5 is not universally better; outcomes depend on the vectors and corpus.

| Configuration | Selected record IDs | Avg. query cosine | Avg. pairwise cosine | Relevant coverage | Unrelated selected |
| --- | --- | ---: | ---: | ---: | --- |
| Similarity K=3 | grid-template-columns; equal-width-grid-columns; grid-columns-example | 0.967050 | 0.996631 | 1/3 | No |
| MMR lambda=0 | grid-template-columns; font-weight-utilities; grid-gap | 0.667434 | 0.596561 | 2/3 | Yes |
| MMR lambda=0.25 | grid-template-columns; font-weight-utilities; mobile-first-grid | 0.675981 | 0.412750 | 2/3 | Yes |
| MMR lambda=0.5 | grid-template-columns; responsive-breakpoints; grid-gap | 0.870952 | 0.781918 | 3/3 | No |
| MMR lambda=0.75 or 1 | grid-template-columns; equal-width-grid-columns; grid-columns-example | 0.967050 | 0.996631 | 1/3 | No |
| MMR fetchK=3 | grid-template-columns; equal-width-grid-columns; grid-columns-example | 0.967050 | 0.996631 | 1/3 | No |
| MMR fetchK=5 | grid-template-columns; responsive-breakpoints; equal-width-grid-columns | 0.936887 | 0.892287 | 2/3 | No |
| MMR fetchK=8 | grid-template-columns; responsive-breakpoints; grid-gap | 0.870952 | 0.781918 | 3/3 | No |

The independent experiment-local greedy reference agreed with the installed implementation on all non-tied configurations. Its baseline trace chooses `grid-template-columns` first, then `responsive-breakpoints` (objective **0.008686**) and `grid-gap` (objective **0.007805**); these objective values are not cosine scores. For the unselected `grid-columns-example` in the first round, query cosine is 0.950618, maximum redundancy is 0.993447, and its MMR objective is -0.021415. The run verifies one query embedding per similarity or MMR invocation, zero document embeddings during addVectors population and searches, zero calls on retriever creation, and reuse across repeated calls. Empty MMR retrieval returns no documents after one query embedding. A filtered K=3, fetchK=3 run excluded all grid-category records before forming the candidate pool and returned responsive-breakpoints, grid-gap and mobile-first-grid.

Average query cosine and average pairwise cosine are set-level evaluation metrics. Average pairwise cosine averages each unordered pair in the returned set; it is not the MMR penalty, which uses each candidate's maximum cosine to the already selected set at every greedy step. Relevant topic coverage is the number of represented categories among grid-columns, responsive-design and spacing, divided by three. Pairwise average is not applicable for fewer than two results; query average is not applicable for an empty result. Category coverage is synthetic source metadata, not a relevance judgment.

In installed `@langchain/core@1.5.3`/`@langchain/classic@1.0.63`, retriever defaults are K=4, fetchK=20 and lambda=0.5 (the latter two default in the store/MMR implementation). fetchK=3 limits selection to the similarity Top-3; fetchK above the eight stored records considers all eight. The installed implementation does not validate invalid values: observed K=0/-1 returned none, K=1.5 returned two, K=NaN returned one and K=Infinity returned eight; fetchK=0/NaN returned none, -1 returned three, 1.5 returned one and Infinity returned three for K=3. Lambda=2 was accepted. These are JavaScript/runtime implementation observations, not supported application inputs. Exact tie order is not a contract; tests check valid membership without imposing an order. The unrelated font-weight vector demonstrates that strong diversity pressure can include a low query-similarity item. Synthetic vectors show mechanics only, do not represent semantic embeddings and cannot establish that MMR or any lambda is generally preferable.

## Phase 6C: Retrieval Service and Knowledge Base Integration

`initializeKnowledgeBase()` remains the ingestion boundary: it loads and splits files, embeds document chunks once, inserts the precomputed vectors and returns a `MemoryVectorStore`. `createRetriever(store, config?)` is a separate lightweight factory that returns LangChain's native `VectorStoreRetriever`; it neither changes the store nor embeds documents. Its discriminated TypeScript configuration separates similarity options from MMR-only `fetchK` and `lambda`. TypeScript helps callers, while runtime validation also rejects malformed JavaScript inputs before calling `asRetriever()`.

Application defaults are similarity with K=4; MMR defaults to K=4, `fetchK=max(20,k)` when omitted and lambda=0.5. Explicit invalid `fetchK < k` is rejected. Optional fields explicitly set to `undefined` use defaults. Filters use the installed `MemoryVectorStore` predicate type and are forwarded to LangChain; filtering is implementation-specific and is not authorization. Similarity and MMR retrievers can share the same initialized store. Both retain native `invoke()` and Runnable composition (`pipe()`) support. Retriever results are Documents without scores; direct scored search remains a separate vector-store API. Query trimming or blank-query rejection is deferred to a future application boundary.

Run `npm run experiment:retrieval-integration` for an offline end-to-end check using the four unchanged synthetic Markdown fixtures. Exact SHA-256 hashes of the twelve complete chunks map to the approved deterministic four-dimensional vectors; unknown or modified chunk content is rejected. The run loaded 4 files and Documents, produced 12 heading sections and chunks, validated and submitted 12 vectors, and independently verified 12 stored records. Initialization made one document-provider batch call of 12 and zero query calls. Creating similarity K=3 and MMR K=3/fetchK=12/lambda=0.5 retrievers made zero calls. Four invocations made four query-provider calls and no document-provider calls; before/after snapshots confirmed content, metadata, IDs and vectors were unchanged.

For the responsive-grid question, similarity returned the three grid chunks (`Defining a grid container`, `Choosing track sizes`, `Placing items across tracks`); MMR returned `Defining a grid container`, then responsive chunks `Starting with a narrow viewport` and `Adapting columns at larger widths`. For the small-screen text question, similarity returned `Setting readable line length`, `Establishing a type scale`, then the responsive `Adapting columns at larger widths`; MMR returned the first two typography chunks followed by `Adjusting text for small screens`. A separate `pipe()` composition extracted three grid source filenames with one query call and no document re-embedding. Matching vector dimensions alone do not guarantee compatible embedding spaces: production callers must use document and query providers from compatible spaces. These hand-authored synthetic vectors verify wiring and API behavior only, not semantic retrieval quality; MMR is not universally better. Metadata filters do not provide authorization.

## Phase 7A Milestone A: Chat Models and Messages

Embedding models turn text into vectors; chat models accept messages and produce assistant messages. Traditional completion APIs center on a text prompt and text response, while LangChain's `BaseChatModel` extends `BaseLanguageModel` and is a native Runnable. The offline experiment covers `invoke()` and `pipe()` without joining chat generation to retrieval.

`createChatModel()` returns the native `ChatGoogleGenerativeAI` using `gemini-3.5-flash-lite` and the existing `GOOGLE_API_KEY`. It validates a narrow config at runtime as well as by TypeScript: `maxOutputTokens` defaults to 512 and accepts positive safe integers through the selected model's currently published 65,536 output limit. This upper bound is application policy based on published documentation, not a promise that a request will produce that much output. The factory rejects unknown keys and malformed objects, rejects absent or whitespace-only credentials, passes a nonblank key unchanged, sets `maxRetries: 0`, and disables streaming. It does not invoke the model or retain conversation history. Temperature, top-p, top-k and thinking configuration remain at integration/provider defaults.

The offline experiment constructs `SystemMessage`, `HumanMessage`, manual `AIMessage`, `ToolMessage` and `AIMessageChunk` objects. Its synthetic tool call and result share a fixed `tool_call_id`; no tool runs. Structured `AIMessage.content` can be an array of blocks rather than a string. Use public `.text` and `.contentBlocks` accessors instead of assuming string content. Synthetic `id`, usage and response metadata are fixture data; usage metadata is optional and is not presented as Gemini output.

For installed `@langchain/google-genai@2.3.9`, the declared `invoke()` output type is `AIMessageChunk`. Installed source shows the non-streaming GenerateContent mapper constructs an `AIMessage`, while streaming code constructs chunks. A local `AIMessageChunk` implements AI message fields and passes both `AIMessage.isInstance()` and `AIMessageChunk.isInstance()`; those guards overlap. Its class prototype inherits through `BaseMessageChunk`, not `AIMessage`. One successful non-streaming live run with the configured project and model is recorded below; it does not establish compatibility for other accounts, models, versions or streaming.

The experiment uses a test-local `BaseChatModel` fake that captures normalized message snapshots, returns fixed `AIMessage` responses, and can reject deterministically. A string input becomes one HumanMessage; an ordered message array stays ordered. History is explicitly supplied: follow-up-only, three-message history, then follow-up-only again on the same model yields message counts 1, 3, 1, with no implicit history. A separate `pipe()` applies a local text accessor.

`npm run experiment:chat-model` ran offline with the native factory constructor under a synthetic credential while global `fetch` was temporarily replaced with a rejecting stub: the native model was constructed, with zero generation calls and zero intercepted fetch calls. This checks fetch use during construction only; it is not comprehensive network isolation. The experiment never invokes the native model, and all fake-model paths are local, so no provider HTTP request was made. The fake scenarios recorded **7 attempted invocations: 6 fulfilled and 1 rejected**; embedding invocations were zero. This confirms local LangChain behavior only, not Gemini reasoning, memory or service availability.

Gemini 3.5 Flash-Lite supports thinking. Thinking can consume output budget, so a 512-token cap bounds generation but may leave less visible response text or truncate an answer. Google's documented output budget includes thought and answer tokens for thinking models; pricing is based on output including thinking. [Model limits and pricing](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite), [thinking and output limits](https://ai.google.dev/gemini-api/docs/thinking). `maxRetries: 0` disables LangChain AsyncCaller retries; it does not prove every SDK or transport layer has no retry behavior. Successful project/model compatibility remains unverified.

### Phase 7A: Chat Models, Messages and Guarded Live Experiment

Embedding models map text to vectors; chat models accept messages and return assistant responses. LangChain messages include `SystemMessage` for instructions, `HumanMessage` for user input, `AIMessage` for assistant output and `ToolMessage` for tool results. Tool-call IDs connect an assistant's requested call to its result; constructing these messages does not execute a tool. Message `content` may be a string or structured blocks, so use public `.text` and `.contentBlocks` accessors rather than assuming plain text. Usage and response metadata are optional. `AIMessage` and `AIMessageChunk` represent complete and incremental message forms; the Google integration declares `AIMessageChunk` as its output type, while its installed non-streaming mapper produced `AIMessage` in the live run below. This observation is specific to that integration version and non-streaming path.

The chat model factory returns the native `ChatGoogleGenerativeAI` Runnable and holds no conversation state. The application must explicitly include earlier turns in a request. The offline experiment used a deterministic fake `BaseChatModel` to verify message normalization, tool-call association, optional/synthetic metadata, repeated requests, explicit history and `pipe()` composition. It recorded seven fake invocations (six fulfilled, one expected rejection); no provider calls were made. These fake responses verify application input handling, not model reasoning or memory.

The separately guarded live experiment uses one `gemini-3.5-flash-lite` instance from `@langchain/google-genai@2.3.9` with `@langchain/core@1.5.3`, non-streaming, a 512-token output limit and `maxRetries: 0`. It sent only the three fixed synthetic scenarios: a CSS Grid question with a system instruction; a favorite-language question without history; and the same follow-up with a fixed TypeScript conversation explicitly supplied. Calls were sequential, with a fresh 30-second client-side cancellation signal each time. No retrieval or embedding requests were used.

One authorized live run completed all three application-level invocations. All returned runtime `AIMessage` instances (`AIMessage.isInstance()` true, `AIMessageChunk.isInstance()` false), string content with a standardized `text` block, finish reason `STOP`, and no reported truncation. The installed declaration and observed runtime class differ; this single result does not generalize to other providers, versions or streaming modes.

| Scenario | Observed response | Input / output / total tokens | Duration |
| --- | --- | ---: | ---: |
| Basic CSS Grid generation | CSS Grid helps a developer arrange web page elements in both rows and columns simultaneously to create complex, two-dimensional layouts. | 22 / 24 / 46 | 4,083 ms |
| Favorite language without history | You haven't told me your favorite programming language yet! What is it? | 11 / 16 / 27 | 791 ms |
| Favorite language with explicit history | You said your favorite programming language is TypeScript. | 26 / 9 / 35 | 872 ms |

The same model instance was reused, but generated answers were not appended to later messages. The no-history response indicated insufficient information; with the fixed history supplied, the model identified TypeScript. The example demonstrates explicit application history only and does not prove universal behavior or absence of provider-side state.

The run reported 3 attempted, 3 fulfilled, 0 rejected and 0 unattempted scenarios; aggregate duration was 5,748 ms. Reported usage was 59 input, 49 output and 108 total tokens. Thinking-token usage and provider-reported model version were unavailable, not zero or inferred. At the verified Standard paid rates, the known reported-token component is estimated at **$0.0001402** (59 × $0.30/M input plus 49 × $2.50/M output). This is not a billing record or complete cost if separate thinking usage was not surfaced; thinking must not be double-counted if already included in reported output usage. The first call was slower than later calls, but the cause is unknown; this is not a performance benchmark.

The live runner rejects CLI arguments, uses fixed in-code messages, suppresses raw provider errors and stops at the first rejected invocation. Its application call counts do not measure HTTP attempts. `maxRetries: 0` disables LangChain AsyncCaller retries, not necessarily retries in every SDK or transport layer. The 30-second signal is client-side and cannot guarantee remote processing or billing stops. The 512-token cap bounds output but may constrain visible text or yield incomplete output; output usage may include thinking, whose separate count was unavailable here. No output is retried or expanded automatically. The offline tests and live observations establish this project's tested behavior, not comprehensive provider compatibility, answer quality or production latency.

## Phase 7B: Prompt Templates and Prompt Values

LangChain prompt templates describe reusable prompt structure with named inputs; they are separate from JavaScript template literals. `PromptTemplate` creates a string prompt, while `ChatPromptTemplate` creates ordered role-tagged messages. Their `inputVariables` identify template variables. `format()` returns a string, `formatMessages()` returns structured messages, and `invoke()` returns a `PromptValue` Runnable output. `StringPromptValue` can convert to one HumanMessage; `ChatPromptValue` retains its message roles. Installed `@langchain/core@1.5.3` uses `StringPromptValue` and `ChatPromptValue` runtime classes extending `BasePromptValue`.

`npm run experiment:prompt-template` demonstrates `fromTemplate()`, explicit construction, message tuples and fixed messages, template reuse, escaped braces (`{{` and `}}`), and that inserted brace text is not interpolated recursively. In this installed version, missing variables reject, extra input keys are ignored, empty values are accepted, and numeric values are stringified. Normal application inputs should supply all expected string values; permissive behavior is recorded for learning, not relied on as validation.

`partial()` returns a new prompt with some inputs filled. The original remains unchanged, later inputs can be formatted repeatedly, and a caller value overrides a partial value in the installed version. Deterministic function-based partial values are reevaluated each formatting call. Partials are not immutable configuration, security controls or conversation memory. `MessagesPlaceholder` inserts supplied history in order; it does not store or fetch history. Required missing history rejects, empty history inserts nothing, and optional placeholders accept omission. The installed version still lists optional placeholder names in `inputVariables`. It also coerces a single string as one message-like value; application code should supply valid message arrays rather than rely on that permissive behavior. Formatting creates a new output array but preserves supplied `BaseMessage` object instances; it does not deep-clone messages.

Prompt templates are Runnables: the experiment checks local `invoke()`, `batch()` and a simple `pipe()` transformation. These only format prompts and values; they perform no model inference. The same is true of the illustrative RAG template, which formats synthetic context and a question without connecting the retriever or generating an answer. Formatting does not establish factual grounding. Retrieved text is untrusted data; message roles and delimiters alone are not complete security boundaries. This template is illustrative, not the production answer prompt.

The experiment and tests verify these observations against the installed package. See the official LangChain references for [`PromptTemplate`](https://reference.langchain.com/javascript/langchain-core/prompts/PromptTemplate), [`ChatPromptTemplate`](https://reference.langchain.com/javascript/langchain-core/prompts/ChatPromptTemplate), [`MessagesPlaceholder`](https://reference.langchain.com/javascript/langchain-core/prompts/MessagesPlaceholder), and [`PromptValue`](https://reference.langchain.com/javascript/langchain-core/prompt_values). Online reference pages may describe a different package patch version; installed source is used for version-specific behavior.

## Agentic Development

Agentic development uses an AI coding agent to carry out bounded tasks. Inputs are a goal, project instructions, and review criteria; outputs are proposed code or documentation changes and verification results. Keep work within the approved phase, inspect the diff, and let a person review before committing.

## Run and Build

```bash
npm install
npm run build
npm test
npm run dev
```

Pass a different documentation directory to the CLI with `npm run dev -- path/to/docs`.

Run the four chunking experiments with `npm run experiment -- docs/tailwind-v4`; pass another directory after `--` to inspect a custom corpus.

`npm test` uses Node's built-in test runner with `--test-isolation=none` because the default runner's worker-process spawn is blocked by this sandbox (`EPERM`).
