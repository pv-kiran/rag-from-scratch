import assert from "node:assert/strict";
import { mkdtemp, mkdir, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { DocumentEmbeddingServiceError } from "../dist/document-embedding-service.js";
import { initializeKnowledgeBase } from "../dist/knowledge-base.js";

const FIXTURE_FILES = {
  "layout.md": "# Grid layout\nGrid uses columns and rows to arrange content.\n",
  "type.mdx": "# Typography\nTypography controls font size, weight, and line height.\n",
};

async function createFixtureDirectory(files = FIXTURE_FILES) {
  const directory = await mkdtemp(path.join(os.tmpdir(), "ask-docs-kb-"));
  for (const [name, content] of Object.entries(files)) {
    const filePath = path.join(directory, name);
    await mkdir(path.dirname(filePath), { recursive: true });
    await writeFile(filePath, content, "utf8");
  }
  return directory;
}

function createProviders({ invalidDimensions = false, fail = false } = {}) {
  const documentProvider = {
    calls: 0,
    inputs: [],
    async embedDocuments(texts) {
      this.calls += 1;
      this.inputs.push(...texts);
      if (fail) throw new Error("synthetic provider failure");
      return texts.map((text) => {
        if (invalidDimensions) return [1, 2];
        return /typography/i.test(text) ? [0, 0, 1] : [1, 0, 0];
      });
    },
  };
  const queryProvider = {
    embedDocumentsCalls: 0,
    queryCalls: 0,
    async embedDocuments() {
      this.embedDocumentsCalls += 1;
      throw new Error("query provider document embedding must not be used");
    },
    async embedQuery(query) {
      this.queryCalls += 1;
      return /typography/i.test(query) ? [0, 0, 1] : [1, 0, 0];
    },
  };
  return { documentProvider, queryProvider };
}

function options(providers, overrides = {}) {
  return {
    documentEmbeddingProvider: providers.documentProvider,
    queryEmbeddingProvider: providers.queryProvider,
    expectedDimensions: 3,
    ...overrides,
  };
}

async function withDirectory(files, run) {
  const directory = await createFixtureDirectory(files);
  try {
    return await run(directory);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
}

test("initializes end-to-end with expected statistics, associations, metadata, and public search", async () => {
  await withDirectory(FIXTURE_FILES, async (directory) => {
    const providers = createProviders();
    const initialized = await initializeKnowledgeBase(directory, options(providers));
    assert.deepEqual(initialized.stats, {
      loadedFileCount: 2,
      sourceDocumentCount: 2,
      headingSectionCount: 2,
      finalChunkCount: 2,
      embeddedDocumentCount: 2,
      submittedVectorCount: 2,
    });
    assert.equal(providers.documentProvider.calls, 1);
    assert.deepEqual(providers.documentProvider.inputs.map((text) => text.includes("Grid") ? "grid-layout" : "typography"), ["grid-layout", "typography"]);
    assert.equal(providers.queryProvider.queryCalls, 0);
    assert.equal(providers.queryProvider.embedDocumentsCalls, 0);

    const results = await initialized.store.similaritySearchWithScore("grid query", 2);
    assert.deepEqual(results.map(([document]) => document.metadata.source), ["layout.md", "type.mdx"]);
    assert.match(results[0][0].pageContent, /Grid uses columns and rows/);
    assert.deepEqual(results[0][0].metadata.headingPath, ["Grid layout"]);
    assert.equal(results[0][0].metadata.chunkIndex, 0);
    assert.equal(results[0][1], 1);
    assert.match(results[1][0].pageContent, /Typography controls/);
  });
});

test("repeated public searches reuse document vectors and call only the query provider", async () => {
  await withDirectory(FIXTURE_FILES, async (directory) => {
    const providers = createProviders();
    const { store } = await initializeKnowledgeBase(directory, options(providers));
    const documentCallsAfterInitialization = providers.documentProvider.calls;
    await store.similaritySearch("grid query", 1);
    await store.similaritySearch("typography query", 1);
    assert.equal(providers.documentProvider.calls, documentCallsAfterInitialization);
    assert.equal(providers.queryProvider.queryCalls, 2);
    assert.equal(providers.queryProvider.embedDocumentsCalls, 0);
  });
});

test("each successful initialization returns an independent fresh store", async () => {
  await withDirectory(FIXTURE_FILES, async (directory) => {
    const firstProviders = createProviders();
    const secondProviders = createProviders();
    const first = await initializeKnowledgeBase(directory, options(firstProviders));
    const second = await initializeKnowledgeBase(directory, options(secondProviders));
    assert.notStrictEqual(first.store, second.store);
    assert.equal(firstProviders.documentProvider.calls, 1);
    assert.equal(secondProviders.documentProvider.calls, 1);
    assert.equal(firstProviders.queryProvider.queryCalls, 0);
    assert.equal(secondProviders.queryProvider.queryCalls, 0);
  });
});

test("empty directories and whitespace-only datasets fail clearly before embedding", async () => {
  await withDirectory({}, async (directory) => {
    const providers = createProviders();
    await assert.rejects(initializeKnowledgeBase(directory, options(providers)), /at least one Markdown or MDX file/);
    assert.equal(providers.documentProvider.calls, 0);
  });
  await withDirectory({ "blank.md": "  \n\t\n" }, async (directory) => {
    const providers = createProviders();
    await assert.rejects(initializeKnowledgeBase(directory, options(providers)), /no usable text chunks/);
    assert.equal(providers.documentProvider.calls, 0);
  });
});

test("invalid provider vectors and provider failures propagate as embedding service errors", async () => {
  await withDirectory(FIXTURE_FILES, async (directory) => {
    const invalid = createProviders({ invalidDimensions: true });
    await assert.rejects(
      initializeKnowledgeBase(directory, options(invalid)),
      (error) => error instanceof DocumentEmbeddingServiceError && error.category === "invalid-provider-response",
    );
    assert.equal(invalid.queryProvider.queryCalls, 0);

    const failing = createProviders({ fail: true });
    await assert.rejects(
      initializeKnowledgeBase(directory, options(failing)),
      (error) => error instanceof DocumentEmbeddingServiceError && error.category === "provider-failure",
    );
    assert.equal(failing.queryProvider.queryCalls, 0);
  });
});

test("loader failures propagate without constructing a searchable result", async () => {
  const missingDirectory = path.join(os.tmpdir(), `ask-docs-missing-${Date.now()}`);
  const providers = createProviders();
  await assert.rejects(initializeKnowledgeBase(missingDirectory, options(providers)), /ENOENT/);
  assert.equal(providers.documentProvider.calls, 0);
  assert.equal(providers.queryProvider.queryCalls, 0);
});

test("optional batch and splitter configuration reaches existing components", async () => {
  const longFixture = { "long.md": `# Grid layout\n${"Grid words preserve deterministic content. ".repeat(12)}` };
  await withDirectory(longFixture, async (directory) => {
    const providers = createProviders();
    const initialized = await initializeKnowledgeBase(directory, options(providers, {
      batchSize: 1,
      splitterConfig: { chunkSize: 40, chunkOverlap: 5 },
    }));
    assert.ok(initialized.stats.finalChunkCount > 1);
    assert.equal(initialized.stats.embeddedDocumentCount, initialized.stats.finalChunkCount);
    assert.equal(providers.documentProvider.calls, initialized.stats.finalChunkCount);
    assert.equal(providers.queryProvider.queryCalls, 0);
    const results = await initialized.store.similaritySearch("grid query", initialized.stats.finalChunkCount);
    assert.equal(results.length, initialized.stats.finalChunkCount);
    assert.ok(results.every((document) => document.pageContent.length <= 40));
  });
});
