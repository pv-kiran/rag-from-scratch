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
The developer owns the prompt, Zod schema and retrieval evaluation.
The Phase 4C through Phase 6C ingestion and retrieval work is complete. Phases 7A through 7D are complete. Phase 7E is complete at checkpoint `e4a7a00f457e8554bc28dc9eeef3088b489ff7ee` (`feat: add advanced Runnable composition and RAG preparation experiments`). Phase 7F offline implementation and verification are complete in the approved nine-file scope; its final Git checkpoint is pending separate approval. Do not begin Phase 7G without separate approval. Do not run real generation or embedding requests, connect to external providers, or implement future phases without explicit authorization. No tools, agents, LangGraph, or persistent conversation memory are authorized by this scope.

### Phase 7F approved scope
- Create only `src/experiments/output-parser-experiment.ts`, `src/experiments/offline-rag-experiment.ts`, `tests/output-parser.test.mjs`, and `tests/offline-rag.test.mjs`.
- Modify only `package.json`, `README.md`, `AGENTS.md`, `src/experiments/rag-preparation-experiment.ts` (minimal preparation exports), and `src/experiments/context-formatting-experiment.ts` (minimal prompt export).
- Reuse the installed parser, existing deterministic fake chat model and embeddings, original synthetic fixtures, existing preparation composition, and context formatter.
- Keep the complete RAG chain experiment-local and offline. Do not modify production modules, fixtures, or the existing fake chat model helper. Do not perform real generation or embedding, begin Phase 7G, stage files, or commit without separate approval.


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
