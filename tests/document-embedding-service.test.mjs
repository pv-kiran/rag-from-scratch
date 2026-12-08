import assert from "node:assert/strict";
import test from "node:test";
import { Document } from "@langchain/core/documents";
import {
  DocumentEmbeddingServiceError,
  embedDocumentsInBatches,
} from "../dist/document-embedding-service.js";

function documentsWithText(texts) {
  return texts.map(
    (pageContent, index) =>
      new Document({
        id: `document-${index + 1}`,
        pageContent,
        metadata: { source: `sample-${index + 1}.md` },
      }),
  );
}

function deterministicProvider(onCall = () => {}) {
  return {
    calls: [],
    async embedDocuments(texts) {
      this.calls.push([...texts]);
      return onCall(texts, this.calls.length) ?? texts.map((_, index) => [index + 1, 1]);
    },
  };
}

const options = { expectedDimensions: 2, batchSize: 2 };

test("embeds sequential batches and keeps a smaller final batch", async () => {
  const provider = deterministicProvider();
  const documents = documentsWithText([" first ", "second", "third", "fourth", "fifth"]);

  const result = await embedDocumentsInBatches(documents, provider, options);

  assert.deepEqual(provider.calls, [[" first ", "second"], ["third", "fourth"], ["fifth"]]);
  assert.deepEqual(result.map((item) => item.document), documents);
  assert.equal(result.length, documents.length);
});

test("uses the default batch size of twenty", async () => {
  const provider = deterministicProvider();
  const documents = documentsWithText(Array.from({ length: 21 }, (_, index) => `text ${index}`));

  await embedDocumentsInBatches(documents, provider, { expectedDimensions: 2 });

  assert.deepEqual(provider.calls.map((batch) => batch.length), [20, 1]);
});

test("empty input returns no results, provider calls or progress events", async () => {
  const provider = deterministicProvider();
  const progress = [];

  const result = await embedDocumentsInBatches([], provider, {
    expectedDimensions: 2,
    onProgress: (value) => progress.push(value),
  });

  assert.deepEqual(result, []);
  assert.deepEqual(provider.calls, []);
  assert.deepEqual(progress, []);
});

test("rejects invalid batch size or expected dimensions before calling the provider", async () => {
  const provider = deterministicProvider();
  const documents = documentsWithText(["text"]);

  for (const batchSize of [0, -1, 1.5]) {
    await assert.rejects(
      embedDocumentsInBatches(documents, provider, { expectedDimensions: 2, batchSize }),
      (error) => error instanceof DocumentEmbeddingServiceError && error.category === "invalid-input",
    );
  }
  for (const expectedDimensions of [0, -1, 1.5]) {
    await assert.rejects(
      embedDocumentsInBatches(documents, provider, { expectedDimensions }),
      (error) => error instanceof DocumentEmbeddingServiceError && error.category === "invalid-input",
    );
  }

  assert.deepEqual(provider.calls, []);
});

test("validates every document before the first provider call", async () => {
  const provider = deterministicProvider();
  const documents = documentsWithText(["valid one", "valid two", " \n\t "]);

  await assert.rejects(
    embedDocumentsInBatches(documents, provider, options),
    (error) => error instanceof DocumentEmbeddingServiceError && error.category === "invalid-input",
  );
  assert.deepEqual(provider.calls, []);
});

test("rejects empty content while preserving valid content exactly", async () => {
  const provider = deterministicProvider();
  const documents = documentsWithText([" \n "]);

  await assert.rejects(embedDocumentsInBatches(documents, provider, options), /non-whitespace text/);
  assert.deepEqual(provider.calls, []);

  const valid = documentsWithText(["  exact content\n"]);
  await embedDocumentsInBatches(valid, provider, options);
  assert.deepEqual(provider.calls, [["  exact content\n"]]);
});

test("rejects incorrect vector counts with a safe invalid-response error", async () => {
  const provider = deterministicProvider(() => [[1, 2]]);
  const documents = documentsWithText(["first", "second"]);

  await assert.rejects(
    embedDocumentsInBatches(documents, provider, options),
    (error) => error instanceof DocumentEmbeddingServiceError && error.category === "invalid-provider-response",
  );
});

test("rejects empty vectors returned by a provider that resolved successfully", async () => {
  const provider = deterministicProvider(() => [[]]);
  const documents = documentsWithText(["a valid document"]);

  await assert.rejects(
    embedDocumentsInBatches(documents, provider, { expectedDimensions: 2 }),
    (error) => error instanceof DocumentEmbeddingServiceError && error.category === "invalid-provider-response",
  );
});

test("rejects wrong dimensions, inconsistent dimensions, NaN and Infinity", async () => {
  const documents = documentsWithText(["first", "second"]);
  const invalidResponses = [
    [[1], [2]],
    [[1, 2], [3]],
    [[Number.NaN, 1], [2, 3]],
    [[Number.POSITIVE_INFINITY, 1], [2, 3]],
  ];

  for (const vectors of invalidResponses) {
    const provider = deterministicProvider(() => vectors);
    await assert.rejects(
      embedDocumentsInBatches(documents, provider, options),
      (error) => error instanceof DocumentEmbeddingServiceError && error.category === "invalid-provider-response",
    );
  }
});

test("rejects zero-magnitude vectors without assuming normalized vectors", async () => {
  const provider = deterministicProvider(() => [[0, 0]]);

  await assert.rejects(
    embedDocumentsInBatches(documentsWithText(["valid"]), provider, { expectedDimensions: 2 }),
    (error) => error instanceof DocumentEmbeddingServiceError && error.category === "invalid-provider-response",
  );

  const nonNormalizedProvider = deterministicProvider(() => [[2, 3]]);
  const result = await embedDocumentsInBatches(
    documentsWithText(["valid"]),
    nonNormalizedProvider,
    { expectedDimensions: 2 },
  );
  assert.deepEqual(result[0]?.embedding, [2, 3]);
});

test("associates each vector with the original Document, identifier and metadata", async () => {
  const documents = documentsWithText(["first", "second"]);
  const provider = deterministicProvider((_, callNumber) =>
    callNumber === 1 ? [[10, 1], [20, 2]] : undefined,
  );

  const result = await embedDocumentsInBatches(documents, provider, options);

  assert.equal(result[0]?.document, documents[0]);
  assert.equal(result[0]?.document.id, "document-1");
  assert.deepEqual(result[0]?.document.metadata, { source: "sample-1.md" });
  assert.deepEqual(result.map((item) => item.embedding), [[10, 1], [20, 2]]);
});

test("preserves input order and does not mutate input documents, metadata or arrays", async () => {
  const documents = Object.freeze(documentsWithText(["first", "second", "third"]));
  for (const document of documents) {
    Object.freeze(document.metadata);
    Object.freeze(document);
  }
  const originalContent = documents.map((document) => document.pageContent);
  const originalMetadata = documents.map((document) => document.metadata);
  const provider = deterministicProvider((batch, callNumber) =>
    batch.map((_, index) => [callNumber * 10 + index, 1]),
  );

  const result = await embedDocumentsInBatches(documents, provider, options);

  assert.deepEqual(result.map((item) => item.document.pageContent), originalContent);
  assert.deepEqual(result.map((item) => item.document.metadata), originalMetadata);
  assert.deepEqual(result.map((item) => item.embedding), [[10, 1], [11, 1], [20, 1]]);
});

test("reports progress only after each complete batch validates", async () => {
  const provider = deterministicProvider();
  const progress = [];

  await embedDocumentsInBatches(documentsWithText(["a", "b", "c", "d", "e"]), provider, {
    ...options,
    onProgress: (value) => progress.push(value),
  });

  assert.deepEqual(progress, [
    { completedDocuments: 2, totalDocuments: 5, completedBatches: 1, totalBatches: 3 },
    { completedDocuments: 4, totalDocuments: 5, completedBatches: 2, totalBatches: 3 },
    { completedDocuments: 5, totalDocuments: 5, completedBatches: 3, totalBatches: 3 },
  ]);
});

test("does not report progress when any vector in a batch is invalid", async () => {
  const provider = deterministicProvider(() => [[1, 2], [0, 0]]);
  const progress = [];

  await assert.rejects(
    embedDocumentsInBatches(documentsWithText(["first", "second"]), provider, {
      ...options,
      onProgress: (value) => progress.push(value),
    }),
    (error) => error.category === "invalid-provider-response",
  );
  assert.deepEqual(progress, []);
});

test("processes application batches sequentially", async () => {
  let activeCalls = 0;
  let maximumActiveCalls = 0;
  const provider = {
    async embedDocuments(texts) {
      activeCalls += 1;
      maximumActiveCalls = Math.max(maximumActiveCalls, activeCalls);
      await new Promise((resolve) => setTimeout(resolve, 5));
      activeCalls -= 1;
      return texts.map(() => [1, 2]);
    },
  };

  await embedDocumentsInBatches(documentsWithText(["a", "b", "c", "d"]), provider, options);

  assert.equal(maximumActiveCalls, 1);
});

test("provider failure stops later batches and suppresses its raw error", async () => {
  let calls = 0;
  const provider = {
    async embedDocuments(texts) {
      calls += 1;
      if (calls === 2) throw new Error("provider-secret and raw document text");
      return texts.map(() => [1, 2]);
    },
  };

  await assert.rejects(
    embedDocumentsInBatches(documentsWithText(["first", "second", "third", "fourth", "fifth"]), provider, options),
    (error) => {
      assert.equal(error.category, "provider-failure");
      assert.equal(error.batchNumber, 2);
      assert.equal(error.completedDocuments, 2);
      assert.doesNotMatch(error.message, /provider-secret|raw document text|third/);
      assert.equal(error.cause, undefined);
      return true;
    },
  );
  assert.equal(calls, 2);
});

test("a progress callback failure stops later batches and rejects safely", async () => {
  let calls = 0;
  const provider = {
    async embedDocuments(texts) {
      calls += 1;
      return texts.map(() => [1, 2]);
    },
  };

  await assert.rejects(
    embedDocumentsInBatches(documentsWithText(["first", "second", "third"]), provider, {
      ...options,
      onProgress: async () => {
        throw new Error("callback-secret and document content");
      },
    }),
    (error) => {
      assert.equal(error.category, "progress-callback-failure");
      assert.equal(error.completedDocuments, 2);
      assert.doesNotMatch(error.message, /callback-secret|document content/);
      assert.equal(error.cause, undefined);
      return true;
    },
  );
  assert.equal(calls, 1);
});
