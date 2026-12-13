# Ask the Docs — Development Journey

## Project objective

Ask the Docs began as a TypeScript project for learning how to build a retrieval-augmented generation (RAG) application with LangChain.js. It now has an interactive CLI that indexes a small, project-authored documentation set, retrieves relevant chunks, asks Gemini for a structured answer, and validates citation IDs before showing sources.

## Technology stack

- Node.js, TypeScript, and ESM.
- LangChain.js: `@langchain/core`, `@langchain/classic`, `@langchain/textsplitters`, and `@langchain/google-genai`.
- Gemini embeddings and chat generation, enabled for the synthetic dataset in live use.
- Zod for structured answer validation.
- Node’s built-in test runner for automated tests.
- An in-memory `MemoryVectorStore`; it is rebuilt at startup.

## Quick index

- [Architecture at a glance](#architecture-at-a-glance)
- [Phase 1 — Project foundation](#phase-1-project-foundation)
- [Phase 2 — Document chunking](#phase-2-document-chunking)
- [Phase 3 — Embeddings](#phase-3-embeddings)
- [Phase 4 — Vector store and knowledge base](#phase-4-vector-store-and-knowledge-base)
- [Phase 5 — Retrieval](#phase-5-retrieval)
- [Phase 6 — Generation and LangChain components](#phase-6-generation-and-langchain-components)
- [Phase 7 — Working RAG application](#phase-7-working-rag-application)
- [Phase 8 — Answer quality and debugging](#phase-8-answer-quality-and-debugging)
- [Phase 9 — Verification and publication preparation](#phase-9-verification-and-publication-preparation)
- [Implementation file map](#implementation-file-map)
- [Complete question lifecycle](#complete-question-lifecycle)
- [Important development lessons](#important-development-lessons)
- [Current project status](#current-project-status)
- [Deferred improvements](#deferred-improvements)

## Architecture at a glance

The application uses the synthetic dataset by default. The local Tailwind documentation snapshot is a separate, ignored dataset and cannot be sent to a provider: the application fails closed for that selection.

```mermaid
flowchart LR
  Docs[Four approved synthetic Markdown files] --> Load[Load and split]
  Load --> Embed[Gemini document embeddings]
  Embed --> Store[In-memory vector store]
  Q[Question] --> Query[Gemini query embedding]
  Store --> Retrieve[Similarity Top-K retrieval]
  Query --> Retrieve
  Retrieve --> Format[Context formatter and budget]
  Format --> Prompt[System and question prompt]
  Q --> Prompt
  Prompt --> Model[Gemini structured output]
  Model --> Validate[Zod and citation validation]
  Format --> Sources[Included source mapping]
  Sources --> Validate
  Validate --> CLI[Answer and resolved citations]
```

The stages below follow the repository’s commit history, from `517fcb5` (initial ingestion work) through `6596b4a` (publication documentation). “Experiment” means a learning or verification path; it does not necessarily mean that the CLI uses that component.

<a id="phase-1-project-foundation"></a>
## Phase 1 — Project foundation

### Step 1 — Set up TypeScript and load Markdown

**What:** The project was set up as a strict TypeScript ESM application, then a loader was added for `.md` and `.mdx` files.

**Why:** Source text needs a repeatable path into the later document and chunk pipeline.

**How:**

- Recursively enumerate supported files and sort by relative path.
- Normalize stored paths to `/` separators so metadata is stable across operating systems.
- Keep loaded file text unchanged.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [tsconfig.json](tsconfig.json) | TypeScript compiler options | Strict NodeNext build from `src` to ignored `dist`. |
| [package.json](package.json) | `build`, `test`, `ask` scripts | Defines the build, test, experiment, and CLI entry points. |
| [src/document-loader.ts](src/document-loader.ts) | `loadMarkdownFiles()` | Loads sorted Markdown and MDX files with relative paths. |
| [src/index.ts](src/index.ts) | Initial loader entry point | Prints a local ingestion preview during early development. |

**Diagram:**

```mermaid
flowchart LR
  Dir[Documentation directory] --> Walk[Recursive file discovery]
  Walk --> Sort[Sort relative paths]
  Sort --> Files[LoadedFile path and content]
```

**Outcome:** Input ordering and source paths became stable, making conversion and later provenance tracking possible.

**Verification:** Loader tests cover nested paths, sorting, supported extensions, and read failures.

### Step 2 — Convert source files into LangChain Documents

**What:** Raw files were converted into LangChain `Document` instances without changing their page content.

**Why:** Splitters, vector stores, and retrievers use Documents to carry both text and metadata.

**How:**

- Map `LoadedFile.content` to `pageContent`.
- Store the relative source path in `metadata.source`.
- Keep conversion separate from filesystem access.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [src/document-transformer.ts](src/document-transformer.ts) | `toDocuments()` | Converts loaded files into Documents with source metadata. |
| [src/document-loader.ts](src/document-loader.ts) | `LoadedFile` | Defines the loader output shape. |
| [tests/document-splitter.test.mjs](tests/document-splitter.test.mjs) | Document fixtures | Exercises source and text handling through splitting. |

**Diagram:**

```mermaid
flowchart LR
  File[LoadedFile] --> Content[pageContent]
  File --> Source[metadata.source]
  Content --> Doc[LangChain Document]
  Source --> Doc
```

**Outcome:** The project gained one document representation used by chunking, embedding, retrieval, and context formatting.

**Verification:** Conversion and downstream tests confirm source metadata survives the pipeline.

### Step 3 — Prepare and record dataset provenance

**What:** A pinned subset of Tailwind CSS v4.3 documentation was collected locally for ingestion and chunking work; a manifest records its provenance and selection.

**Why:** Dataset processing must be repeatable and its origin must remain visible.

**How:**

- The manifest identifies the upstream repository, commit, version, selected paths, and counts.
- The current local snapshot contains 56 MDX files. Later chunking measured 563 heading sections and 1,246 final chunks.
- The official documentation directory is Git-ignored and excluded from provider transmission. The Tailwind framework’s MIT license is separate from the docs repository’s licensing statement.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [dataset-manifest.json](dataset-manifest.json) | Dataset metadata | Records the pinned snapshot and licensing note, not document bodies. |
| [.gitignore](.gitignore) | `docs/tailwind-v4/` rule | Keeps the local third-party corpus out of Git. |
| [src/document-loader.ts](src/document-loader.ts) | `loadMarkdownFiles()` | Loads a caller-selected directory; it does not select a corpus itself. |

**Diagram:**

```mermaid
flowchart LR
  Upstream[Local pinned source snapshot] --> Select[Selected documentation paths]
  Select --> Manifest[Version and provenance manifest]
  Select --> Local[Ignored local corpus]
  Local --> Loader[Loader only when explicitly used]
```

**Outcome:** The project could inspect a real MDX corpus locally while keeping dataset identity and handling limits explicit.

**Verification:** Manifest counts and local corpus analyses are recorded in [README.md](README.md). The official corpus was not sent to Gemini and is not part of the published repository.

<a id="phase-2-document-chunking"></a>
## Phase 2 — Document chunking

### Step 4 — Split at headings, then split oversized sections

**What:** Chunking was implemented as two stages: preserve Markdown heading sections when possible, and recursively split only sections that exceed the configured size.

**Why:** Heading-based chunks preserve topic boundaries; recursive splitting handles very long sections that would otherwise exceed embedding limits.

**How:**

- Scan ATX headings while tracking fenced code, so `#` inside a code fence is not treated as a section boundary.
- Keep heading hierarchy, source, title, and zero-based chunk index in metadata.
- Use `RecursiveCharacterTextSplitter` for oversized sections, with 1,000-character chunks and 150-character overlap by default.
- Add zero-based `partIndex` and `partCount` after recursive splitting.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [src/document-splitter.ts](src/document-splitter.ts) | `splitDocumentsByHeading()` | Preserves section text and builds heading paths. |
| [src/recursive-splitter.ts](src/recursive-splitter.ts) | `splitOversizedDocuments()` | Splits only oversized sections and records part metadata. |
| [src/experiments/chunking-experiment.ts](src/experiments/chunking-experiment.ts) | Chunking reports | Compares heading, recursive, and hybrid approaches. |
| [tests/document-splitter.test.mjs](tests/document-splitter.test.mjs), [tests/recursive-splitter.test.mjs](tests/recursive-splitter.test.mjs) | Splitter tests | Check boundaries, metadata, limits, and preservation behavior. |

**Diagram:**

```mermaid
flowchart LR
  Doc[Source Document] --> Headings[Heading sections]
  Headings --> Size{Within 1000 characters?}
  Size -->|Yes| Keep[Keep section]
  Size -->|No| Split[Recursive split with 150 overlap]
  Keep --> Chunks[Final chunks with source and heading metadata]
  Split --> Chunks
```

**Outcome:** Most sections retain their heading context while oversized sections can be embedded in bounded pieces.

**Verification:** On the local Tailwind snapshot, 56 files became 563 heading sections and 1,246 final chunks; none exceeded the configured size. Recursive boundaries can trim whitespace, and long code examples can be split across parts, so adjacent chunks are not guaranteed to reconstruct byte-for-byte.

<a id="phase-3-embeddings"></a>
## Phase 3 — Embeddings

### Step 5 — Add Gemini embeddings and vector checks

**What:** Gemini embedding integration and local vector math were added, with separate document and query task types.

**Why:** Semantic retrieval compares vectors created in a compatible embedding space; malformed vectors must be rejected before storage or ranking.

**How:**

- Use `gemini-embedding-001` with 3,072 dimensions and distinguish `RETRIEVAL_DOCUMENT` from `RETRIEVAL_QUERY`.
- Validate vector count, dimension, finite values, and nonzero magnitude.
- Implement cosine similarity and ranking locally for deterministic comparisons.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [src/embeddings.ts](src/embeddings.ts) | `createGoogleEmbeddings()` | Creates the Google embeddings client and task configuration. |
| [src/vector-utils.ts](src/vector-utils.ts) | Vector validation and magnitude | Enforces consistent numeric vector shape. |
| [src/similarity.ts](src/similarity.ts) | `cosineSimilarity()`, `rankDocumentsByCosineSimilarity()` | Implements deterministic local similarity calculations. |
| [src/experiments/similarity-experiment.ts](src/experiments/similarity-experiment.ts) | Similarity comparison | Compares manual ranking with vector-store ranking. |

**Diagram:**

```mermaid
flowchart LR
  Text[Document chunk] --> DocTask[RETRIEVAL_DOCUMENT]
  Question[User question] --> QueryTask[RETRIEVAL_QUERY]
  DocTask --> DocVector[Document vector]
  QueryTask --> QueryVector[Query vector]
  DocVector --> Check[Dimension and finite checks]
  QueryVector --> Check
  Check --> Compare[Cosine similarity]
```

**Outcome:** Both ingestion and search can use the same vector space, and vector failures are surfaced before ranking.

**Verification:** Deterministic vector tests compare cosine values and validate malformed dimensions, non-finite values, and zero vectors. Historical live synthetic-only embedding runs are recorded in README; they do not validate answer quality.

### Step 6 — Batch document embedding safely

**What:** A reusable batch service embeds chunks sequentially in bounded groups and associates each returned vector with its original Document.

**Why:** Batching avoids one application call per chunk while allowing response validation and progress reporting.

**How:**

- Validate all documents and service options before invoking the provider.
- Send only each batch’s `pageContent`; validate returned vector count and values.
- Preserve order and metadata; do not mutate source Documents.
- Report safe failure categories without including raw provider details.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [src/document-embedding-service.ts](src/document-embedding-service.ts) | `embedDocumentsInBatches()` | Batches embedding requests and validates their results. |
| [tests/document-embedding-service.test.mjs](tests/document-embedding-service.test.mjs) | Embedding service tests | Verifies order, validation, failure, and progress behavior. |
| [src/experiments/document-embedding-integration.ts](src/experiments/document-embedding-integration.ts) | Fake integration providers | Tests provider association offline. |

**Diagram:**

```mermaid
flowchart LR
  Chunks[Ordered chunks] --> Batch[Slice into batches]
  Batch --> Provider[Embedding provider]
  Provider --> Validate[Validate count and vectors]
  Validate --> Pair[Pair vector with original Document]
  Pair --> Next{More batches?}
  Next -->|Yes| Batch
  Next -->|No| Result[Ordered embedded Documents]
```

**Outcome:** Document embedding became a reusable, testable ingestion stage, separate from retrieval-time query embedding.

**Verification:** Offline fakes cover valid and rejected batches. Provider-call counts are application-level calls, not a measurement of underlying HTTP attempts or SDK retries.

<a id="phase-4-vector-store-and-knowledge-base"></a>
## Phase 4 — Vector store and knowledge base

### Step 7 — Store precomputed vectors and initialize once

**What:** The project integrated LangChain’s in-memory `MemoryVectorStore` and created one knowledge-base initializer that runs the entire ingestion pipeline.

**Why:** Retrieval needs stored text, metadata, and compatible vectors that can be queried repeatedly during a CLI session.

**How:**

- Load files, create Documents, split, and embed them in order.
- Add existing vectors and their Documents to the store with `addVectors()`.
- Return store statistics and accept fake providers for offline tests.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [src/knowledge-base.ts](src/knowledge-base.ts) | `initializeKnowledgeBase()` | Builds Documents, chunks, embeddings, and an in-memory store. |
| [src/experiments/vector-store-experiment.ts](src/experiments/vector-store-experiment.ts) | Memory store experiments | Checks adding and searching stored vectors. |
| [src/experiments/knowledge-base-offline.ts](src/experiments/knowledge-base-offline.ts) | Offline knowledge-base run | Uses deterministic local providers. |
| [tests/knowledge-base.test.mjs](tests/knowledge-base.test.mjs) | Initialization tests | Checks record counts, metadata, and provider calls. |

**Diagram:**

```mermaid
flowchart LR
  Files[Markdown or MDX files] --> Docs[Documents]
  Docs --> Chunks[Final chunks]
  Chunks --> Embeddings[Validated embeddings]
  Chunks --> Pair[Vector and Document pairs]
  Embeddings --> Pair
  Pair --> Store[MemoryVectorStore]
```

**Outcome:** The system can initialize one searchable store and reuse it for multiple questions without re-embedding documents each time.

**Verification:** Offline tests independently inspect stored records and confirm one-time initialization plus later query embedding. The CLI initializes once per session.

<a id="phase-5-retrieval"></a>
## Phase 5 — Retrieval

### Step 8 — Add similarity retrieval and a validated retriever factory

**What:** A factory was added for a native LangChain retriever, with similarity search as the default and validated Top-K/filter settings.

**Why:** The question needs to select a bounded set of passages before context construction.

**How:**

- Embed the question with the store’s query embedding provider.
- Rank matching stored vectors and return Documents in retrieval order.
- Default the application to similarity retrieval with K=4 for the synthetic dataset.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [src/retrieval-service.ts](src/retrieval-service.ts) | `createRetriever()` | Validates search configuration and creates the native retriever. |
| [src/experiments/retriever-experiment.ts](src/experiments/retriever-experiment.ts) | Retriever experiment | Checks the retriever’s Document output and invocation. |
| [src/experiments/retrieval-integration-experiment.ts](src/experiments/retrieval-integration-experiment.ts) | Synthetic integration | Checks retrieval order and stored-record integrity. |

**Diagram:**

```mermaid
flowchart LR
  Q[Question] --> QE[Query embedding]
  QE --> Rank[Similarity rank against stored vectors]
  Store[(MemoryVectorStore)] --> Rank
  Rank --> TopK[Top K Documents]
```

**Outcome:** Search became a reusable Runnable-compatible component that can be connected to later LangChain steps.

**Verification:** Tests validate default K, invalid options, metadata filters, ordering, and exactly one query embedding per retrieval call.

### Step 9 — Explore MMR and metadata filtering

**What:** Maximum Marginal Relevance (MMR) retrieval was implemented and compared with similarity search; metadata filtering is supported by the factory.

**Why:** Similarity can return near-duplicate chunks. MMR balances query relevance with diversity among selected results.

**How:**

- MMR retrieves a candidate pool using `fetchK`, then selects K items using a relevance/diversity trade-off controlled by `lambda`.
- Validate `fetchK >= k` and `lambda` in `[0, 1]`.
- Keep MMR as an experiment; the CLI currently uses similarity Top-K.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [src/retrieval-service.ts](src/retrieval-service.ts) | `RetrieverConfig`, `createRetriever()` | Defines similarity, MMR, and filter options. |
| [src/experiments/mmr-experiment.ts](src/experiments/mmr-experiment.ts) | MMR comparisons | Measures result diversity across lambda settings. |
| [tests/mmr-experiment.test.mjs](tests/mmr-experiment.test.mjs) | MMR tests | Checks deterministic candidate and result behavior. |

**Diagram:**

```mermaid
flowchart LR
  Q[Question vector] --> Candidates[fetchK relevant candidates]
  Store[(Stored vectors)] --> Candidates
  Candidates --> Select[Greedy relevance and diversity selection]
  Select --> Results[K varied Documents]
```

**Outcome:** The project can compare retrieval strategies, while the production CLI keeps a single, understandable default.

**Verification:** Fake-vector experiments show algorithm behavior only; they do not establish semantic relevance or which strategy gives better answers on live data.

<a id="phase-6-generation-and-langchain-components"></a>
## Phase 6 — Generation and LangChain components

### Step 10 — Learn chat models, messages, and prompts

**What:** The project added a Gemini chat-model factory, message experiments, and prompt template experiments.

**Why:** A retrieved context must be paired with an explicit user question and clear system instructions before generation.

**How:**

- Create `ChatGoogleGenerativeAI` with validated output limits and `maxRetries: 0`.
- Explore `SystemMessage`, `HumanMessage`, `AIMessage`, tool-call messages, and explicitly supplied conversation history.
- Compare `PromptTemplate` and `ChatPromptTemplate`, including variable validation and message roles.
- Keep history an explicit experiment input; the application has no conversation memory.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [src/chat-model.ts](src/chat-model.ts) | `createChatModel()` | Configures the Gemini chat model without invoking it. |
| [src/experiments/chat-model-experiment.ts](src/experiments/chat-model-experiment.ts) | `DeterministicChatModel` | Fake model used to test messages and invocation behavior. |
| [src/experiments/prompt-template-experiment.ts](src/experiments/prompt-template-experiment.ts) | Prompt experiments | Checks prompt values, message formatting, and explicit history. |
| [tests/chat-prompt-template.test.mjs](tests/chat-prompt-template.test.mjs) | Prompt tests | Verifies message order and prompt inputs. |

**Outcome:** Prompt variables and model message boundaries became explicit and independently testable.

**Verification:** Offline tests use deterministic local components. Historical live chat tests used fixed synthetic prompts; they are not quality evaluation of the expanded documentation set.

### Step 11 — Format bounded context with source mappings

**What:** A pure context formatter was built to convert retrieved Documents into model-facing labeled blocks and application-facing source mappings.

**Why:** The model needs concise evidence, while the application needs reliable source identity for citation validation and display.

**How:**

- Format each included chunk under a request-local `[Source S1]` label, with JSON-quoted file and heading metadata.
- Preserve page content exactly and join blocks with `\n\n---\n\n`.
- Budget the complete formatted text in UTF-16 code units (default 5,000); select only a whole-document prefix and stop at the first non-fitting block.
- Return included sources, exact evidence, exclusions, and statistics separately; no sentinel is added for empty context.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [src/context-formatter.ts](src/context-formatter.ts) | `formatContext()` | Validates and formats complete evidence blocks under a character budget. |
| [src/experiments/context-formatting-experiment.ts](src/experiments/context-formatting-experiment.ts) | Formatting integration | Measures format lengths and tests prompt placement. |
| [tests/context-formatter.test.mjs](tests/context-formatter.test.mjs) | Formatter tests | Covers exact representation, budget edges, metadata, and non-mutation. |

**Diagram:**

```mermaid
flowchart LR
  Retrieved[Ordered Documents] --> Validate[Validate all Documents]
  Validate --> Candidate[Format next complete source block]
  Candidate --> Fit{Fits remaining UTF-16 budget?}
  Fit -->|Yes| Include[Append block and source mapping]
  Include --> Candidate
  Fit -->|No| Stop[Exclude this and later Documents]
  Include --> Result[Context, sources, statistics]
  Stop --> Result
```

**Outcome:** Prompt context now has a strict, testable budget and the application retains exact included evidence for later validation.

**Verification:** Tests check exact-fit and one-unit-short boundaries, separator/header overhead, Unicode length, empty context, and exclusion statistics. The default is an application policy, not a model token limit.

### Step 12 — Compose Runnables and study LCEL

**What:** Learning experiments wrapped ordinary functions with `RunnableLambda` and composed them with `pipe()`, `RunnableSequence`, `RunnableParallel`/`RunnableMap`, and `RunnablePassthrough`/`assign()`.

**Why:** Runnable contracts allow prompts, retrievers, formatters, and models with different operations to share a composition interface.

**How:**

- Compare direct calls with `invoke()`, `batch()`, and `stream()`.
- Test sequence order, configuration forwarding, error propagation, and concurrency using deterministic functions.
- Use passthrough/parallel branches to retain an original question or application data alongside transformed results.
- In installed `@langchain/core@1.5.3`, experiments record that composition-level `maxConcurrency` is not a global cap on nested leaf branches; batch result order remains input order, and a rejected batch does not cancel already-started work.
- Keep examples in experiment files; do not add a generic production orchestration framework.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [src/experiments/runnable-experiment.ts](src/experiments/runnable-experiment.ts) | RunnableLambda and sequence experiments | Demonstrates basic invoke, batch, stream, and pipe behavior. |
| [src/experiments/advanced-runnable-experiment.ts](src/experiments/advanced-runnable-experiment.ts) | Sequence/parallel/assign experiments | Covers advanced composition and controlled failure/concurrency. |
| [src/experiments/rag-preparation-experiment.ts](src/experiments/rag-preparation-experiment.ts) | `preparationChain()` | Preserves question plus formatted evidence in `PreparedRagInput`. |
| [tests/advanced-runnable.test.mjs](tests/advanced-runnable.test.mjs) | Runnable tests | Tests installed-version behavior with bounded controlled operations. |

**Diagram:**

```mermaid
flowchart LR
  Input[Input] --> A[Runnable A: trim]
  A --> B[Runnable B: uppercase]
  B --> C[Runnable C: prefix]
  Input --> P[Parallel mapping]
  P --> Original[Passthrough: original]
  P --> Transform[Runnable: derived value]
  Original --> Join[Named result object]
  Transform --> Join
```

**Outcome:** The experiments establish how to compose and preserve data without assuming that composition automatically improves speed, cost, or correctness.

**Verification:** The offline retrieval-to-formatter comparison preserved the same context, sources, and stats as sequential calls. Controlled concurrency tests use synchronization and bounded cleanup, not timing sleeps.

### Step 13 — Add output parsing and a complete offline RAG chain

**What:** A `StringOutputParser` experiment and fake-model RAG chain connected retrieval, formatting, prompt construction, model invocation, parsing, and evidence preservation.

**Why:** Generation returns a message object, but the application needs a validated, usable string while retaining application-level sources.

**How:**

- Inspect `AIMessage.content` and `.text` versus `StringOutputParser` behavior for plain, structured, and non-text content.
- The public JavaScript class is `StringOutputParser` (its internal `lc_name()` is `StrOutputParser`); a synthetic `transform()` probe preserved two `AIMessageChunk` boundaries as two text chunks.
- Compare prompt/model/parser execution sequentially and through LCEL.
- Preserve `PreparedRagInput` on a separate branch while generating the answer.
- Use a deterministic fake model; this chain verifies pipeline contracts, not answer quality.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [src/experiments/output-parser-experiment.ts](src/experiments/output-parser-experiment.ts) | `runOutputParserExperiment()` | Tests parser behavior and synthetic message chunks. |
| [src/experiments/offline-rag-experiment.ts](src/experiments/offline-rag-experiment.ts) | Offline RAG composition | Compares sequential and composed execution using fake providers. |
| [src/experiments/rag-preparation-experiment.ts](src/experiments/rag-preparation-experiment.ts) | Preparation chain exports | Supplies the question-preserving retrieval stage. |
| [tests/offline-rag.test.mjs](tests/offline-rag.test.mjs) | Offline chain tests | Verifies stages, boundaries, failure propagation, and result preservation. |

**Diagram:**

```mermaid
flowchart LR
  Question --> Prepare[Retrieve, format, preserve question]
  Prepare --> Prompt[ChatPromptTemplate]
  Prompt --> Fake[Deterministic fake chat model]
  Fake --> Parse[StringOutputParser]
  Parse --> Answer[Answer string]
  Prepare --> Evidence[Sources and formatting stats]
  Answer --> Result[Offline RagResult]
  Evidence --> Result
```

**Outcome:** The complete offline pipeline demonstrates data flow, source preservation, and downstream failure behavior before the interactive service was built.

**Verification:** Fake model and embedding counts, source maps, exact question/context, budget cases, and error skips are asserted. Synthetic chunks in transform tests are not claims about Gemini token streaming.

<a id="phase-7-working-rag-application"></a>
## Phase 7 — Working RAG application

### Step 14 — Validate structured answers and citations in a RAG service

**What:** The application gained a reusable `createRagService()` that retrieves, formats, generates a Zod-validated structured answer, and resolves citations to included sources.

**Why:** A model response must meet an application contract and may cite only sources actually placed in its context.

**How:**

- Define `{status, answer, citations}` with Zod and use Gemini’s structured-output Runnable.
- Require a nonempty answer and citations for `answered`; reject unknown source IDs and inline source labels not present in the citation array.
- Deduplicate repeated citation IDs and resolve source/heading plus trusted URL mappings.
- Return a canonical not-found response for empty formatted context or a valid `not_found`; keep provider, parsing, schema, and citation failures as technical errors.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [src/answer-schema.ts](src/answer-schema.ts) | `structuredAnswerSchema` | Validates the model’s status, answer, and citation ID fields. |
| [src/rag-service.ts](src/rag-service.ts) | `createRagService()`, `createStructuredAnswerRunnable()` | Orchestrates retrieval, formatting, generation, and citation resolution. |
| [src/tailwind-source-urls.ts](src/tailwind-source-urls.ts) | `tailwindSourceUrl()` | Maps only trusted pinned Tailwind filenames to official docs URLs. |
| [tests/rag-service.test.mjs](tests/rag-service.test.mjs) | Service tests | Covers valid/invalid citations, abstention, and technical failures. |

**Diagram:**

```mermaid
flowchart LR
  Docs[Retrieved Documents] --> Format[Context and included source map]
  Question --> Format
  Format --> Empty{Context empty?}
  Empty -->|Yes| NotFound[Canonical not-found answer; skip model]
  Empty -->|No| Model[Structured Gemini response]
  Model --> Schema[Zod validation]
  Schema --> Status{Status}
  Status -->|not_found| Abstain[No citations]
  Status -->|answered| Cite[Validate IDs against included sources]
  Cite --> Resolve[Resolve source and heading]
```

**Outcome:** The app can return structured answers and resolved source metadata without treating citations as proof that every claim is supported.

**Verification:** Offline fake services cover answered/not-found responses, bad schemas, unknown IDs, citation duplication, empty context, and provider errors.

**Diagram:**

```mermaid
flowchart TD
  Stage[Application stage] --> Outcome{Stage result}
  Outcome -->|No context| Abstain[Return not_found without generation]
  Outcome -->|Valid not_found response| Abstain
  Outcome -->|Provider or parser failure| Error[Return safe technical error]
  Outcome -->|Schema or citation failure| Reject[Reject invalid response]
  Outcome -->|Valid answered response| Answer[Return answer and resolved sources]
```

### Step 15 — Add the interactive CLI and safe dataset boundary

**What:** `npm run ask` now starts an interactive session, initializes the knowledge base once, and handles multiple questions until exit or input closure.

**Why:** A CLI provides a usable end-to-end application without adding a web server or persistent database.

**How:**

- Load optional `.env`, validate `ASK_*` settings and `GOOGLE_API_KEY`, and display the chosen dataset.
- Before constructing providers, verify the four-file synthetic fixture allowlist and SHA-256 hashes; guard outbound document batches against the exact approved chunk sequence.
- Embed document chunks once in batches of 5, 5, and 2; create one in-memory store and reuse it for questions.
- Skip blank input, render answer/citations, sanitize user-facing failures, and continue after question-level errors.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [src/ask.ts](src/ask.ts) | `initializeAskService()` | Preflights fixtures, creates providers/store/retriever/service, and starts the CLI. |
| [src/ask-cli.ts](src/ask-cli.ts) | `runAskCli()` | Manages startup, prompt loop, output, and clean exit. |
| [src/ask-config.ts](src/ask-config.ts) | `resolveAskConfig()`, `assertDatasetTransmissionAllowed()` | Validates dataset and runtime settings; fails closed for Tailwind. |
| [src/experiments/synthetic-fixture-safety.ts](src/experiments/synthetic-fixture-safety.ts) | Fixture preflight | Checks original synthetic file names and hashes. |
| [.env.example](.env.example) | Environment template | Shows setting names without a credential value. |
| [tests/ask-cli.test.mjs](tests/ask-cli.test.mjs) | CLI tests | Covers question loop, blank input, errors, and exit behavior. |

**Diagram:**

```mermaid
flowchart TD
  Start[npm run ask] --> Config[Load env and validate config]
  Config --> Guard[Check selected dataset and fixture hashes]
  Guard --> Init[Embed approved chunks and build store once]
  Init --> Loop[Read question]
  Loop --> Exit{exit, quit, or closed input?}
  Exit -->|No| Ask[Retrieve and answer]
  Ask --> Show[Display answer and citations]
  Show --> Loop
  Exit -->|Yes| Done[Close cleanly]
```

**Outcome:** The app supports repeated questions per session without rebuilding embeddings, while its outbound-document boundary is explicit.

**Verification:** CLI/service tests use fake providers and do not make API requests. The synthetic data is project-authored educational material, not Tailwind Labs documentation. The ignored official Tailwind snapshot remains disabled for provider transmission.

<a id="phase-8-answer-quality-and-debugging"></a>
## Phase 8 — Answer quality and debugging

### Step 16 — Improve answer instructions, retrieval settings, and diagnostics

**What:** The prompt was revised to favor useful partial answers and original illustrative code when evidence supports it; retrieval and context settings became configurable, and optional debug information was added.

**Why:** A narrow prompt or limited evidence can yield an unhelpful abstention, while debugging should show what retrieval actually supplied without making duplicate provider calls.

**How:**

- Ask for a direct, developer-friendly answer, practical examples, utility explanations, and supported alternatives; answer the supported part when only part of a request is evidenced.
- Keep synthetic defaults at Top-K 4, 5,000 UTF-16 context units, and 4,096 output tokens. The larger Tailwind mode proposes K=8 and 16,000 units, but is fail-closed and those values are not tuned.
- In debug mode, display ranked files/headings, included/excluded blocks, budget use, similarity scores where available, and retrieval/generation durations.
- Reuse the current query vector for debug scoring; do not retrieve or embed the question a second time.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [src/rag-service.ts](src/rag-service.ts) | `ANSWER_SYSTEM_INSTRUCTIONS`, `createRagService()` | Defines evidence-bounded answer behavior and debug reporting. |
| [src/ask-config.ts](src/ask-config.ts) | `resolveAskConfig()` | Validates retrieval, context, output, and debug settings. |
| [src/ask-cli.ts](src/ask-cli.ts) | Debug rendering | Displays retrieved/included/excluded sources and timings on request. |
| [tests/rag-service.test.mjs](tests/rag-service.test.mjs) | Prompt/debug tests | Checks partial-answer wording and that debug adds no query call. |

**Diagram:**

```mermaid
flowchart LR
  Retrieved[Single retrieval result and query vector] --> Debug[Rank and score locally]
  Retrieved --> Format[Format under configured budget]
  Format --> Prompt[Detailed but evidence-bounded prompt]
  Format --> Stats[Included and excluded source stats]
  Debug --> Display[Optional CLI debug report]
  Stats --> Display
```

**Outcome:** The user can inspect retrieval and budget decisions while normal CLI output stays concise; prompt changes permit partial answers but do not guarantee grounding.

**Verification:** Settings validation, debug output, prompt construction, and no-duplicate-query behavior are covered offline. The full Tailwind dataset is not enabled.

### Step 17 — Expand original educational documentation after an abstention investigation

**What:** After a live synthetic-dataset question retrieved grid chunks but returned `not_found`, the four original educational fixtures were expanded with original explanations and practical examples.

**Why:** The retrieved evidence needed enough concrete technical detail and syntax to support explanatory answers and code examples.

**How:**

- Expand Grid, Flexbox, responsive design, and typography coverage with original prose and HTML/CSS/Tailwind examples.
- Keep the answer schema and citation validation, while instructing the model to answer meaningful supported portions and state limitations.
- Improve safe provider diagnostics to distinguish common configuration, quota, transport, structured-output, schema, and citation failures where available.
- Re-run fixture hashes, chunk checks, deterministic retrieval, offline prompt, and fake-model integration.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [tests/fixtures/synthetic-layout-docs/grid-layout.md](tests/fixtures/synthetic-layout-docs/grid-layout.md) | Original grid guide | Documents grid tracks, spans, gaps, responsiveness, and examples. |
| [tests/fixtures/synthetic-layout-docs/flex-layout.md](tests/fixtures/synthetic-layout-docs/flex-layout.md) | Original Flexbox guide | Documents flex direction, alignment, wrapping, and examples. |
| [tests/fixtures/synthetic-layout-docs/responsive-layout.md](tests/fixtures/synthetic-layout-docs/responsive-layout.md) | Original responsive guide | Documents mobile-first breakpoints and responsive layouts. |
| [tests/fixtures/synthetic-layout-docs/typography.md](tests/fixtures/synthetic-layout-docs/typography.md) | Original typography guide | Documents text size, weight, line height, alignment, and examples. |
| [src/experiments/synthetic-fixture-safety.ts](src/experiments/synthetic-fixture-safety.ts) | Hash preflight | Prevents unreviewed fixture changes from entering guarded outbound batches. |

**Outcome:** The educational dataset remains four files and 12 chunks, but includes more usable examples. Its utility syntax was checked against official references; the prose and examples are original and independent of Tailwind Labs.

**Verification:** The expansion passed offline tests, build, fixture integrity, outbound guard, retrieval, formatting, and fake-model integration. The expanded content and updated prompt have **not** been verified with live Gemini answer-quality tests. An earlier six-question MVP smoke test predates the expansion and included partial answers and unexpected abstentions.

<a id="phase-9-verification-and-publication-preparation"></a>
## Phase 9 — Verification and publication preparation

### Step 18 — Consolidate safety checks and prepare repository documentation

**What:** Deterministic fakes, guarded dataset transmission, integrity checks, licensing notes, and publication documentation were consolidated before the project was prepared for public hosting.

**Why:** The project contains provider integrations and a separate local third-party corpus; tests and publication must not expose credentials or accidentally transmit/commit restricted text.

**How:**

- Keep automated tests offline through fake embeddings/chat, and use explicit allowlists and hashes for the only approved document payloads.
- Ignore `.env`, `dist`, `node_modules`, and `docs/tailwind-v4/`; provide only a blank-key `.env.example`.
- Add the root MIT license for original project code and synthetic educational fixtures; it does not license third-party Tailwind docs.
- Prepare README and license publication material without creating a public repository or pushing changes.

**Implementation files:**

| File | Function or component | Responsibility |
|---|---|---|
| [README.md](README.md) | Setup, workflow, safety, limitations | Records current project behavior and verification notes. |
| [LICENSE](LICENSE) | MIT text | Covers original project work, not the local Tailwind docs snapshot. |
| [dataset-manifest.json](dataset-manifest.json) | Pinned documentation metadata | Records provenance and states local-only restrictions. |
| [.gitignore](.gitignore) | Local-only paths | Keeps corpus, env files, dependencies, and build output out of Git. |
| [AGENTS.md](AGENTS.md) | Development/security rules | Records project scope and credential-handling rules. |

**Diagram:**

```mermaid
flowchart LR
  Fixtures[Original approved fixtures] --> Hash[Allowlist and SHA-256 preflight]
  Hash --> Batch[Exact guarded document batches]
  Batch --> Provider[Gemini only in an approved live run]
  Tailwind[Ignored third-party docs] --> Block[Fail-closed transmission guard]
  Env[Local .env] --> Ignore[Git ignore and safe diagnostics]
```

**Outcome:** Project-authored code and fixtures are separated from the unlicensed local documentation snapshot, and publication preparation can be reviewed without publishing.

**Verification:** The latest recorded automated suite has 288 passing tests. That count covers the repository test state recorded before this learning document; tests were not rerun while writing it. The final checkpoint is `6596b4ade3d5507657189e6e7352714a50d5528a` (`docs: prepare Ask the Docs for public publication`).

## Implementation file map

| Area | Main files |
|---|---|
| Ingestion | [src/document-loader.ts](src/document-loader.ts), [src/document-transformer.ts](src/document-transformer.ts) |
| Chunking | [src/document-splitter.ts](src/document-splitter.ts), [src/recursive-splitter.ts](src/recursive-splitter.ts) |
| Embeddings | [src/embeddings.ts](src/embeddings.ts), [src/document-embedding-service.ts](src/document-embedding-service.ts), [src/vector-utils.ts](src/vector-utils.ts), [src/similarity.ts](src/similarity.ts) |
| Vector storage | [src/knowledge-base.ts](src/knowledge-base.ts), [src/experiments/vector-store-experiment.ts](src/experiments/vector-store-experiment.ts) |
| Retrieval | [src/retrieval-service.ts](src/retrieval-service.ts), [src/experiments/retrieval-integration-experiment.ts](src/experiments/retrieval-integration-experiment.ts), [src/experiments/mmr-experiment.ts](src/experiments/mmr-experiment.ts) |
| Context engineering | [src/context-formatter.ts](src/context-formatter.ts), [src/experiments/context-formatting-experiment.ts](src/experiments/context-formatting-experiment.ts) |
| Generation | [src/chat-model.ts](src/chat-model.ts), [src/rag-service.ts](src/rag-service.ts) |
| Validation | [src/answer-schema.ts](src/answer-schema.ts), [src/rag-service.ts](src/rag-service.ts) |
| CLI | [src/ask.ts](src/ask.ts), [src/ask-cli.ts](src/ask-cli.ts) |
| Configuration | [src/ask-config.ts](src/ask-config.ts), [.env.example](.env.example), [package.json](package.json) |
| Experiments | [src/experiments](src/experiments) |
| Tests | [tests](tests) |
| Safety and provenance | [src/experiments/synthetic-fixture-safety.ts](src/experiments/synthetic-fixture-safety.ts), [dataset-manifest.json](dataset-manifest.json), [.gitignore](.gitignore), [AGENTS.md](AGENTS.md) |

## Complete question lifecycle

For each question, the CLI passes the original line to `createRagService().ask()`. The service invokes the already-created similarity retriever once, formats its returned Documents, and skips generation if no context fits. Otherwise it invokes the structured-answer Runnable, validates the schema and checks citations against the formatter’s included source map. The CLI prints the answer and resolved citations; debug details are shown only when enabled.

```mermaid
sequenceDiagram
  actor User
  participant CLI as runAskCli
  participant RAG as createRagService.ask
  participant Retriever as Similarity retriever
  participant Store as MemoryVectorStore
  participant Formatter as formatContext
  participant Prompt as ChatPromptTemplate
  participant Gemini as Gemini structured output
  participant Validator as Zod and citation checks
  User->>CLI: Enter question
  CLI->>RAG: ask(question)
  RAG->>Retriever: invoke(question)
  Retriever->>Store: Embed query and search
  Store-->>Retriever: Ranked Documents
  Retriever-->>RAG: Retrieved Documents
  RAG->>Formatter: Format and budget Documents
  Formatter-->>RAG: Context, sources, stats
  alt Context is empty
    RAG-->>CLI: not_found; generation skipped
  else Context is available
    RAG->>Prompt: question and context
    Prompt->>Gemini: Ordered system and human messages
    Gemini-->>RAG: Structured response
    RAG->>Validator: Validate schema and source IDs
    Validator-->>RAG: Resolved answer and citations
    RAG-->>CLI: RagAnswer
  end
  CLI-->>User: Answer, citations, optional debug
```

## Important development lessons

- Preserve source paths and section metadata at ingestion time; citation display depends on that chain of provenance.
- Validate provider vectors before storing them, and separate document embedding from per-question query embedding.
- Chunk boundaries are a trade-off: heading structure helps context, while recursive size limits bound embedding input; code fences may still span chunks.
- A context budget must include headers and separators, not only evidence text. This project counts JavaScript UTF-16 code units, not model tokens.
- Runnables standardize execution/composition, but ordinary TypeScript is often clearer for small transformations. Batch is not a promise of one provider request; parallelism is not cancellation.
- Keep model-facing prompt text separate from application-facing source mappings and statistics. Request-local labels are useful provenance cues, not security boundaries.
- Citation-ID validation confirms a citation refers to included evidence; it does not prove the cited text supports the associated claim.
- A successful pipeline and deterministic fake model establish wiring, not answer quality. One historical live smoke test found partial answers and unexpected abstentions; the expanded corpus has only offline verification.
- Do not diagnose an abstention as a model defect without reviewing retrieved evidence and prompt instructions. The project expanded its own educational evidence after such an investigation, then verified it offline.

## Current project status

- **Working application:** `npm run ask` starts an interactive CLI using the four approved synthetic Markdown files by default. Knowledge-base embeddings are initialized once per session; repeated questions reuse the in-memory store.
- **Current synthetic configuration:** Similarity retrieval, Top-K 4, 5,000 UTF-16 context units, and 4,096 maximum output tokens. Debug is opt-in with `ASK_DEBUG=true`.
- **Answer path:** Gemini structured output is validated with Zod; citation IDs must match included source IDs. Empty context returns not-found without model invocation. This is not claim-level grounding verification.
- **Educational dataset:** Four original files, 12 final chunks, with Grid, Flexbox, responsive design, and typography explanations and examples. It is project-authored and independent of Tailwind Labs.
- **Official Tailwind corpus:** A local ignored snapshot contains 56 files, 563 heading sections, and 1,246 final chunks. Its docs repository is not open-source licensed; this is distinct from the framework’s MIT license. The corpus remains excluded from Git and disabled for provider transmission.
- **Verification status:** The latest recorded suite had 288 passing tests. The expanded synthetic fixtures and updated prompt passed offline integrity, outbound guard, build, retrieval, formatting, and fake-model integration checks. They have not been tested with live Gemini requests. The earlier six-question smoke test predates the expansion.
- **Historical experiments:** MMR, manual cosine ranking, Runnable composition, parser streaming, and offline fake-model RAG are learning/verification work. The CLI currently uses similarity retrieval and does not stream responses or retain conversation history.

## Deferred improvements

The following were discussed but not implemented as part of the working CLI:

- RAG evaluation datasets and systematic answer-quality/retrieval measurements.
- LangSmith tracing or any external observability service.
- Enabling transmission of the official Tailwind documentation snapshot; this requires established external-processing rights and separate approval.
- Claim-level evidence checks, citation correctness evaluation, relevance thresholds, answerability policies, and prompt-injection defenses.
- Persistent vector storage, conversation memory, a web interface, agents, MCP, or LangGraph.

These items require a future development decision. Their mention here does not authorize implementation or provider transmission.
