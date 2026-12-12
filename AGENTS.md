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
The Phase 4C through Phase 6C ingestion and retrieval work is complete. Phase 7A is complete: the native chat model factory, offline message experiments, guarded live experiment, offline safety verification, provider preflight and one successful explicitly authorized live execution are finished. Phase 7B prompt-template experiments and offline verification are complete. Phase 7C context formatting, synthetic experiments, offline retrieval-to-prompt integration, tests, npm script and documentation are complete. Phase 7D Runnable and LCEL experiments, retrieval-to-formatter integration, tests, npm scripts, documentation and offline verification are complete. Phase 7E Advanced Runnable Composition implementation and offline verification are complete in this pending Git checkpoint. Do not begin Phase 7F without separate approval. Do not connect the prepared input to prompts or chat models in Phase 7E. Do not repeat live generation or embedding requests without explicit authorization. No tool execution, agents, LangGraph or persistent conversation memory are authorized by this scope.

### Phase 7E completed scope
- Create only `src/experiments/advanced-runnable-experiment.ts`, `src/experiments/rag-preparation-experiment.ts`, `tests/advanced-runnable.test.mjs`, and `tests/rag-preparation.test.mjs`.
- Modify only `package.json`, `README.md`, and this `AGENTS.md`.
- Use installed dependencies and synthetic fixtures with deterministic fake embeddings. Keep preparation adapters experiment-local.
- Do not modify production modules, fixtures, or existing experiment helpers. Do not invoke live providers, add Phase 7F behavior, stage files, or commit without separate approval.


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
