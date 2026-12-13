import assert from "node:assert/strict";
import test from "node:test";
import { runRunnableRetrievalIntegrationExperiment } from "../dist/experiments/runnable-retrieval-integration-experiment.js";

const SIMILARITY_IDS = [
  "grid-layout.md#Defining a grid container:0:0",
  "grid-layout.md#Choosing track sizes:1:0",
  "grid-layout.md#Placing items across tracks:2:0",
];
const MMR_IDS = [
  "grid-layout.md#Defining a grid container:0:0",
  "responsive-layout.md#Starting with a narrow viewport:0:0",
  "responsive-layout.md#Adapting columns at larger widths:2:0",
];

test("offline retriever-to-formatter composition matches explicit sequential execution for similarity and MMR", async () => {
  const result = await runRunnableRetrievalIntegrationExperiment();
  assert.deepEqual(result.primaryComparison.similarity.retrievalOrder, SIMILARITY_IDS);
  assert.deepEqual(result.primaryComparison.mmr.retrievalOrder, MMR_IDS);
  for (const strategy of ["similarity", "mmr"]) {
    const comparison = result.primaryComparison[strategy];
    assert.deepEqual(comparison.composed, comparison.sequential);
    assert.equal(comparison.exactFormattedContextAndSourcesMatch, true);
    assert.equal(comparison.sourcePageContentMatchesRetrievedEvidence, true);
    assert.equal(comparison.sourceHeadingPathsAreIndependentCopies, true);
    assert.equal(comparison.formatterExecutionsDuringCompositionConstruction, 0);
    assert.equal(comparison.sequentialFormatterInvocations, 1);
    assert.equal(comparison.queryCalls, 2);
    assert.equal(comparison.composedFormatterInvocations, 1);
  }
});

test("knowledge base initialization and composed-retrieval construction make expected provider calls", async () => {
  const result = await runRunnableRetrievalIntegrationExperiment();
  assert.deepEqual(result.ingestion, {
    loadedFileCount: 4,
    sourceDocumentCount: 4,
    headingSectionCount: 12,
    finalChunkCount: 12,
    embeddedDocumentCount: 12,
    submittedVectorCount: 12,
  });
  assert.equal(result.storedRecordsVerified, 12);
  assert.deepEqual(result.initializationCalls, { document: 1, query: 0 });
  assert.deepEqual(result.compositionConstructionCalls, { document: 0, query: 0 });
});

test("independent default and 1900-code-unit formatter closures preserve approved budget results", async () => {
  const result = await runRunnableRetrievalIntegrationExperiment();
  assert.equal(result.budgetResults.default.contextChars, 2718);
  assert.equal(result.budgetResults.default.includedDocuments, 3);
  assert.equal(result.budgetResults.constrained.contextChars, 1816);
  assert.equal(result.budgetResults.constrained.includedDocuments, 2);
  assert.equal(result.budgetResults.constrained.excludedDocuments, 1);
  assert.equal(result.budgetResults.constrained.remainingContextChars, 84);
  assert.equal(result.budgetResults.firstExcludedBlockChars, 895);
  assert.equal(result.budgetResults.excludedReason, "block-does-not-fit");
  assert.equal(result.budgetResults.retrievalInvocations, 2);
  assert.equal(result.budgetResults.formatterInvocations, 2);
  assert.equal(result.budgetQueryCalls, 2);
});

test("composed formatter preserves full source mapping and stats and leaves store records intact", async () => {
  const result = await runRunnableRetrievalIntegrationExperiment();
  const similarity = result.primaryComparison.similarity.composed;
  assert.deepEqual(similarity.sourceIds, ["S1", "S2", "S3"]);
  assert.deepEqual(similarity.stableIds, SIMILARITY_IDS);
  assert.equal(similarity.contextChars, 2718);
  assert.equal(similarity.includedDocuments, 3);
  assert.equal(result.storedRecordsUnchanged, true);
  assert.equal(result.noDocumentReembedding, true);
});

test("retrieval errors prevent formatter execution and formatter errors propagate through composition", async () => {
  const result = await runRunnableRetrievalIntegrationExperiment();
  assert.equal(result.failures.retrieval.errorPreserved, true);
  assert.equal(result.failures.retrieval.documentProviderCalls, 1);
  assert.equal(result.failures.retrieval.queryAttempts, 1);
  assert.equal(result.failures.retrieval.querySuccesses, 0);
  assert.equal(result.failures.retrieval.formatterInvocations, 0);
  assert.equal(result.failures.retrieval.retries, 0);
  assert.equal(result.failures.retrieval.fallbackDocuments, false);
  assert.equal(result.failures.formatter.directErrorCode, "INVALID_DOCUMENT");
  assert.equal(result.failures.formatter.composedErrorCode, "INVALID_DOCUMENT");
});

test("adapter and integration experiment do not call a chat model or add embedding work during formatting", async () => {
  const result = await runRunnableRetrievalIntegrationExperiment();
  assert.equal(result.totalMainStoreQueryCalls, 6);
  assert.equal(result.primaryQueryCalls, 4);
  assert.equal(result.budgetQueryCalls, 2);
  assert.equal(result.noDocumentReembedding, true);
  assert.equal(result.failures.retrieval.formatterInvocations, 0);
  assert.equal(result.initializationCalls.document, 1);
});
