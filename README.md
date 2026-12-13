# Ask the Docs

Ask the Docs is an interactive documentation RAG CLI built with TypeScript, LangChain.js, Gemini, and Zod. It retrieves relevant chunks, asks for a structured answer, and validates citation IDs against the evidence included in the prompt.

## Quick start

Requirements: Node.js 22.9 or newer and a Gemini API key.

1. Install dependencies with `npm install`.
2. Copy `.env.example` to `.env` and set `GOOGLE_API_KEY`.
3. Run:

```bash
npm run ask
```

The knowledge base initializes once per session. Ask a question, then enter `exit` or `quit` to leave.

Example questions:

- How do I create a responsive grid layout with appropriate spacing?
- How can flex items share space and stay centered?
- How should text size adapt on small screens?
- How can a card span two columns in a grid?

The app displays the answer and resolved file/section citations. Set `ASK_DEBUG=true` in `.env` to show retrieved and included chunks, context budget usage, similarity diagnostics, and stage timings.

## What it does

```
Synthetic Markdown → chunking → Gemini embeddings → in-memory vector store
Question → similarity retrieval → bounded context → Gemini structured answer
         → Zod and citation checks → answer with sources
```

Answers may contain Markdown and code examples when supported by retrieved evidence. Zod validates the response shape; citation validation checks that cited IDs refer to included sources. Neither proves claim-level grounding or answer correctness. Empty context skips generation.

## Dataset and settings

By default, the app uses four hash-checked, project-authored educational files about Grid, Flexbox, responsive design, and typography. They are original material, not copied from Tailwind Labs, and produce 12 chunks.

Synthetic defaults: similarity Top-K 4, context budget 5,000 UTF-16 code units, and output limit 4,096 tokens. Configure with `ASK_TOP_K`, `ASK_MAX_CONTEXT_CHARS`, `ASK_MAX_OUTPUT_TOKENS`, and `ASK_DEBUG`.

A local Tailwind CSS v4.3 snapshot is ignored by Git. Its documentation repository is distinct from the framework’s MIT license, and permission for external AI processing has not been established. Tailwind dataset mode therefore fails closed before provider setup; it is not transmitted or silently substituted. The root MIT license applies to this project’s original code and educational fixtures, not third-party Tailwind documentation.

Live synthetic mode sends the approved fixture chunks for embedding and sends each question with selected context for generation. Check your Gemini project’s model availability, pricing, quota, and data-handling terms before use.

## Development checks

```bash
npm test
npm run build
npm ls --depth=0
```

The latest recorded suite had 288 passing tests. Automated tests use offline fakes. The expanded fixtures and prompt have passed offline verification but have **not** been tested with live Gemini requests. An earlier six-question live smoke test predates the expansion and included partial answers and unexpected abstentions; it is not an answer-quality evaluation.

## Limitations and further reading

The synthetic corpus is small, retrieval has no relevance threshold, and source-ID validation is not claim-level citation validation. The vector store is in memory and rebuilt each session. Prompt instructions do not guarantee grounding or prompt-injection resistance.

See [step.md](step.md) for the implementation journey and [RAG_Interview_Guide.md](RAG_Interview_Guide.md) for interview revision notes. Retrieval/generation evaluation and LangSmith are deferred.
