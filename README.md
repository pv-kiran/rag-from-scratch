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

Hybrid chunking keeps heading-based sections intact when they fit and recursively splits only oversized sections. LangChain's `RecursiveCharacterTextSplitter` prefers paragraph breaks, then line breaks, spaces and characters. Each final Document retains its source, title, heading path and original section index, plus zero-based `partIndex` and `partCount`. A 1,000-character limit and 150-character overlap are configurable defaults. On the local corpus, 56 Documents become 563 heading chunks, of which 215 require splitting, producing 1,246 final chunks (0 over the limit). Recursive output totals 691,147 characters versus 663,456 before splitting. Small sections pass through exactly; recursive splitting trims some boundary whitespace and its measured adjacent suffix/prefix overlap varies (0–148 characters; 343 of 683 part pairs had no exact boundary match). Adjacent parts therefore should not be concatenated as exact source reconstruction. MDX components and fenced examples remain raw text, and long code blocks may be divided.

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

`npm test` uses Node's built-in test runner with `--test-isolation=none` because the default runner's worker-process spawn is blocked by this sandbox (`EPERM`).
