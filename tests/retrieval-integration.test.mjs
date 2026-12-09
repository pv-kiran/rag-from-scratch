import assert from "node:assert/strict";
import test from "node:test";
import {
  APPROVED_CHUNK_VECTORS,
  RETRIEVAL_INTEGRATION_QUESTIONS,
  runRetrievalIntegrationExperiment,
  runRunnableCompositionExperiment,
  stableChunkIdentifier,
} from "../dist/experiments/retrieval-integration-experiment.js";

test("knowledge base initializes once and both retrievers preserve the expected fixture records", async () => {
  const result = await runRetrievalIntegrationExperiment();
  assert.deepEqual(result.stats, {
    loadedFileCount: 4,
    sourceDocumentCount: 4,
    headingSectionCount: 12,
    finalChunkCount: 12,
    embeddedDocumentCount: 12,
    submittedVectorCount: 12,
  });
  assert.equal(result.independentlyVerifiedStoredRecords, 12);
  assert.deepEqual(result.initializationCalls, { document: 1, query: 0 });
  assert.deepEqual(result.documentProvider.batchSizes, [12]);
  assert.equal(result.documentProvider.submittedDocuments, 12);
  assert.deepEqual(result.retrieverCreationCalls, { document: 0, query: 0 });
  assert.equal(result.sameStore, true);
  assert.equal(result.storedSnapshotUnchanged, true);
  assert.equal(result.queryProvider.queryCalls, 4);
  assert.equal(result.queryProvider.successfulCalls, 4);
  assert.equal(result.queryProvider.documentEmbeddingCalls, 0);
  assert.equal(result.documentProvider.calls, 1);
  assert.deepEqual(result.cumulativeCalls, {
    document: { calls: 1, successfulCalls: 1, submittedDocuments: 12 },
    query: { calls: 4, successfulCalls: 4, documentEmbeddingCalls: 0 },
  });

  assert.deepEqual(result.searches.map((search) => search.question), [
    RETRIEVAL_INTEGRATION_QUESTIONS.layout,
    RETRIEVAL_INTEGRATION_QUESTIONS.typography,
  ]);
  assert.deepEqual(result.searches.map((search) => search.similarity.results.map((item) => item.id)), [
    [
      "grid-layout.md#Defining a grid container:0:0",
      "grid-layout.md#Choosing track sizes:1:0",
      "grid-layout.md#Placing items across tracks:2:0",
    ],
    [
      "typography.md#Setting readable line length:1:0",
      "typography.md#Establishing a type scale:0:0",
      "responsive-layout.md#Adapting columns at larger widths:2:0",
    ],
  ]);
  assert.deepEqual(result.searches.map((search) => search.mmr.results.map((item) => item.id)), [
    [
      "grid-layout.md#Defining a grid container:0:0",
      "responsive-layout.md#Starting with a narrow viewport:0:0",
      "responsive-layout.md#Adapting columns at larger widths:2:0",
    ],
    [
      "typography.md#Setting readable line length:1:0",
      "typography.md#Establishing a type scale:0:0",
      "typography.md#Adjusting text for small screens:2:0",
    ],
  ]);
  for (const search of result.searches) {
    assert.deepEqual(search.similarity.calls, { document: 0, query: 1 });
    assert.deepEqual(search.mmr.calls, { document: 0, query: 1 });
    for (const item of [...search.similarity.results, ...search.mmr.results]) {
      assert.ok(item.id.startsWith(`${item.source}#`));
      assert.equal(typeof item.headingPath[0], "string");
    }
  }
});

test("all 12 pinned full-chunk mappings are unique and stable IDs preserve split metadata", () => {
  assert.equal(APPROVED_CHUNK_VECTORS.length, 12);
  assert.equal(new Set(APPROVED_CHUNK_VECTORS.map((item) => item.sha256)).size, 12);
  assert.equal(new Set(APPROVED_CHUNK_VECTORS.map((item) => `${item.source}:${item.heading}:${item.chunkIndex}:${item.partIndex}`)).size, 12);
  assert.deepEqual(APPROVED_CHUNK_VECTORS[0].vector, [0.83, 0.1, 0.54, 0]);
  assert.equal(stableChunkIdentifier({ source: "x.md", headingPath: ["Section", "Subsection"], chunkIndex: 2, partIndex: 1 }), "x.md#Section/Subsection:2:1");
});

test("Runnable composition invokes the native retriever without document re-embedding", async () => {
  const result = await runRunnableCompositionExperiment();
  assert.equal(result.isNativeRetriever, true);
  assert.deepEqual(result.composedResultSources, ["grid-layout.md", "grid-layout.md", "grid-layout.md"]);
  assert.equal(result.documentCalls, 1);
  assert.equal(result.queryCalls, 1);
  assert.equal(result.storedRecords, 12);
});
