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
The Phase 4C.1 injected document embedding service and Phase 4C.2 offline and synthetic-only integration experiments have been implemented and approved.
Phase 5C.2 offline integration verification and the guarded synthetic-only live experiment are implemented. The live experiment was attempted twice and failed without confirmed ingestion or retrieval results; do not retry without separate authorization. For the explicitly approved Phase 5C.3 task only, Codex is authorized to improve safe failure diagnostics and offline tests. No Tailwind corpus transmission, retriever implementation, LLM integration, persistent storage or later phases are authorized.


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
