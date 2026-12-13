# Project: Ask the Docs

## Goal
Build a RAG application while learning LangChain.js and AI engineering.

## Development rules
- Use TypeScript and Node.js.
- Implement only the currently requested feature.
- Do not implement future phases without approval.
- Keep the code simple, readable and modular.
- Avoid unnecessary abstractions and dependencies.
- Use official documentation for library APIs.
- Never hardcode API keys or secrets.

## Learning workflow
Before implementation:
- Explain the concept and the problem it solves.
- Explain the expected input and output.
- Describe the implementation plan.

After implementation:
- Explain the important code and design decisions.
- Explain any new dependencies.
- Provide commands to run and verify the feature.
- Report errors and limitations.

## Human-owned tasks
The developer owns retrieval evaluation. The Phase 8 prompt and Zod response schema are included in the approved MVP implementation scope; they are not a claim of grounding or answer quality.
The Phase 4C through Phase 6C ingestion and retrieval work and all Phase 7 work are complete. Phase 7F is checkpointed at `de42dda5e85bacd3e2a61ce16e3a0d08b689e3dc`. Phase 8 implementation is authorized in this milestone: build the working synthetic-fixture CLI RAG MVP, add focused offline tests, and verify it. Do not use the ignored Tailwind corpus with external providers. Do not make live Gemini requests during implementation or automated tests; live interactive execution requires separate approval. Do not begin Phase 9 or Phase 10. No tools, agents, LangGraph, or persistent conversation memory are authorized by this scope.

### Phase 7F approved scope
- Create only `src/experiments/output-parser-experiment.ts`, `src/experiments/offline-rag-experiment.ts`, `tests/output-parser.test.mjs`, and `tests/offline-rag.test.mjs`.
- Modify only `package.json`, `README.md`, `AGENTS.md`, `src/experiments/rag-preparation-experiment.ts` (minimal preparation exports), and `src/experiments/context-formatting-experiment.ts` (minimal prompt export).
- Reuse the installed parser, existing deterministic fake chat model and embeddings, original synthetic fixtures, existing preparation composition, and context formatter.
- Keep the complete RAG chain experiment-local and offline. Do not modify production modules, fixtures, or the existing fake chat model helper. Do not perform real generation or embedding, begin Phase 7G, stage files, or commit without separate approval.

### Phase 8 approved scope
- Complete the interactive Ask the Docs MVP with a reusable RAG service, Zod-validated structured Gemini output, source-ID citation validation, and an interactive CLI launched with `npm run ask`.
- Reuse the existing document ingestion, splitting, embedding, knowledge-base, retriever, formatter, chat-model, and prompt/Runnable implementations.
- The only external-provider dataset is the four hash-checked synthetic fixtures under `tests/fixtures/synthetic-layout-docs/`. Preserve the existing fixed-query safety guards in experiment modules; interactive questions use a separate bounded query adapter.
- Add focused offline tests with fake providers. Do not send requests during tests or implementation. Do not stage or commit Phase 8 changes until separately approved.
- The complete local Tailwind corpus remains unapproved for transmission. Require separate approval before live interactive execution and before any later phase.

### Phase 8 Tailwind assistant extension
- The Tailwind docs snapshot at `docs/tailwind-v4/` is pinned to `tailwindlabs/tailwindcss.com` commit `7f92c2213315c195dae583d68752da4042da3ade`. Its repository README says the docs repository is not open-source licensed; the framework's MIT license is separate.
- Local corpus inspection is allowed. Do not transmit Tailwind document text for embeddings or generation unless rights for this specific external-processing use are established and the developer separately approves transmission.
- Keep `ASK_DATASET=synthetic` as default, preserve synthetic hash/outbound guards, and fail closed for `ASK_DATASET=tailwind` until enabled through a separately approved change. Never silently select another dataset.
- The approved extension may improve answer detail, configure validated top-K/context/output limits, attach trusted pinned-source links, and add optional retrieval/debug timings without duplicate provider calls. Preserve existing ingestion/retrieval algorithms unless actual offline findings require a scoped correction.
- No real API requests, dependency upgrades, commits, or future-phase work are authorized by the extension.


## Documentation and Version Control

After completing each development phase:

- Update README.md with the important concepts introduced in that phase.
- Keep documentation concise and suitable for future revision.
- Explain what the concept is, why it is needed, its inputs and outputs, and its key takeaways.
- Do not include lengthy implementation explanations, prompt history or debugging logs.
- Preserve existing learning notes.
- Do not document unimplemented features as completed.
- Run the relevant tests and verification commands.
- Review Git changes and suggest a meaningful commit message.
- Do not commit until the developer explicitly approves the changes.
- Never commit secrets, API keys, environment files containing secrets or node_modules.
- Review untracked files as well as tracked diffs before requesting commit approval.
- Keep generated output and temporary verification fixtures out of version control.

## Security

- Never display, retrieve, log, copy, or repeat credential values, tokens, private keys, environment secrets, or authentication headers.
- Do not run commands that dump credential stores or sensitive Git configuration.
- When checking files for secrets, report only whether the check passed and the affected filenames; never print matched values or surrounding text.
- If a credential is accidentally exposed, stop work and report the incident without repeating its value.
