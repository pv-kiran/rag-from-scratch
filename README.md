# Ask the Docs

## Phase 1: document ingestion

Document ingestion reads source files and makes their text available to later RAG steps. It solves the first data preparation problem: gathering a consistent set of source documents from a directory.

This phase uses Node.js file system APIs to recursively load `.md` and `.mdx` files from `docs/`. Each result contains a path relative to that directory and the file's UTF-8 text. Paths are sorted for repeatable output. Empty directories return an empty list; a missing directory is reported by the CLI.

The loader returns plain `LoadedFile` values. It does not split text, create LangChain Documents, generate embeddings, or retrieve content.

Run the loader with:

```bash
npm install
npm run dev
```

Pass a different documentation directory as an optional argument:

```bash
npm run dev -- path/to/docs
```
