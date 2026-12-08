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
