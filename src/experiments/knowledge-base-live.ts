import assert from "node:assert/strict";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import { initializeKnowledgeBase } from "../knowledge-base.js";
import { DocumentEmbeddingServiceError } from "../document-embedding-service.js";
import { createGoogleEmbeddings, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL, TaskType } from "../embeddings.js";
import {
  APPROVED_LIVE_QUESTIONS,
  preflightSyntheticFixtureDirectory,
  validateLiveArguments,
} from "./synthetic-fixture-safety.js";
import { projectRootFromCompiledExperiment } from "./document-embedding-integration.js";
import {
  assertLiveApiKeyConfigured,
  createLiveFailureDiagnostic,
  createGuardedDocumentProvider,
  createGuardedQueryProvider,
  formatLiveFailureDiagnostic,
  type LiveExecutionStage,
} from "./knowledge-base-experiment-support.js";

const EXPECTED_BATCH_SIZES = [5, 5, 2];
const EXPECTED_CHUNKS = 12;

function verifyQuestionSupport(prepared: Awaited<ReturnType<typeof preflightSyntheticFixtureDirectory>>): void {
  const expectedEvidence: Record<string, RegExp> = {
    "grid-layout.md": /Flexible tracks share the space left/i,
    "flex-layout.md": /Cross-axis alignment can keep controls centered/i,
    "responsive-layout.md": /constraints of a small screen|breakpoint/i,
    "typography.md": /smaller size on a narrow viewport/i,
  };
  for (const question of APPROVED_LIVE_QUESTIONS.slice(0, 4)) {
    if (question.expectedSource === undefined) throw new Error("A supported live question is missing its expected source.");
    const source = prepared.files.find((file) => file.path === question.expectedSource);
    assert.ok(source && expectedEvidence[question.expectedSource]?.test(source.content), `Question source is not supported by ${question.expectedSource}.`);
  }
}

async function runLiveKnowledgeBaseExperiment(): Promise<void> {
  const startedAt = performance.now();
  const completedStages: LiveExecutionStage[] = [];
  let stage: LiveExecutionStage = "argument-validation";
  let documentProvider: ReturnType<typeof createGuardedDocumentProvider> | undefined;
  let queryProvider: ReturnType<typeof createGuardedQueryProvider> | undefined;
  let validatedEmbeddingCount: number | undefined;
  let failedQueryIndex: number | undefined;
  try {
    validateLiveArguments(process.argv.slice(2));
    completedStages.push("argument-validation");

    stage = "fixture-preflight";
    const fixtureDirectory = path.join(projectRootFromCompiledExperiment(), "tests", "fixtures", "synthetic-layout-docs");

    // Validate the exact names, raw-byte SHA-256 values, content and chunk baseline before client construction.
    const prepared = await preflightSyntheticFixtureDirectory(fixtureDirectory);
    verifyQuestionSupport(prepared);
    assert.equal(prepared.files.length, 4);
    assert.equal(prepared.chunks.length, EXPECTED_CHUNKS);
    const approvedChunkTexts = prepared.chunks.map((chunk) => chunk.pageContent);
    completedStages.push("fixture-preflight");

    stage = "provider-initialization";
    assertLiveApiKeyConfigured(process.env.GOOGLE_API_KEY);
    const documentClient = createGoogleEmbeddings(TaskType.RETRIEVAL_DOCUMENT);
    const queryClient = createGoogleEmbeddings(TaskType.RETRIEVAL_QUERY);
    documentProvider = createGuardedDocumentProvider(
      approvedChunkTexts,
      EXPECTED_BATCH_SIZES,
      { embedDocuments: (texts) => documentClient.embedDocuments(texts) },
      async () => {
        const current = await preflightSyntheticFixtureDirectory(fixtureDirectory);
        if (current.chunks.length !== approvedChunkTexts.length || current.chunks.some((chunk, index) => chunk.pageContent !== approvedChunkTexts[index])) {
          throw new Error("Live guard rejected a fixture change before provider forwarding.");
        }
      },
    );
    queryProvider = createGuardedQueryProvider(
      APPROVED_LIVE_QUESTIONS.map((question) => question.text),
      { embedQuery: (question) => queryClient.embedQuery(question) },
    );
    completedStages.push("provider-initialization");

    stage = "knowledge-base-initialization";
    const knowledgeBase = await initializeKnowledgeBase(fixtureDirectory, {
      documentEmbeddingProvider: documentProvider,
      queryEmbeddingProvider: queryProvider,
      expectedDimensions: EMBEDDING_DIMENSIONS,
      batchSize: 5,
    });
    validatedEmbeddingCount = knowledgeBase.stats.embeddedDocumentCount;
    completedStages.push("knowledge-base-initialization");
    documentProvider.assertComplete();
    assert.deepEqual(documentProvider.successfulBatchSizes, EXPECTED_BATCH_SIZES);
    assert.equal(knowledgeBase.stats.loadedFileCount, 4);
    assert.equal(knowledgeBase.stats.sourceDocumentCount, 4);
    assert.equal(knowledgeBase.stats.finalChunkCount, EXPECTED_CHUNKS);
    assert.equal(knowledgeBase.stats.submittedVectorCount, EXPECTED_CHUNKS);
    assert.equal(queryProvider.invocations, 0, "Initialization must not embed a query.");

    const initializationDurationMs = performance.now() - startedAt;
    const searchResults = [];
    stage = "query-search";
    for (const [index, question] of APPROVED_LIVE_QUESTIONS.entries()) {
      failedQueryIndex = index + 1;
      const searchStarted = performance.now();
      const results = await knowledgeBase.store.similaritySearchWithScore(question.text, 3);
      const durationMs = performance.now() - searchStarted;
      assert.ok(results.length > 0, "Similarity search should return nearest neighbors, including for the unrelated question.");
      const matchingIndex = question.expectedSource === undefined
        ? -1
        : results.findIndex(([document]) => document.metadata.source === question.expectedSource);
      searchResults.push({ question, durationMs, results, matchingRank: matchingIndex < 0 ? undefined : matchingIndex + 1 });
      completedStages.push("query-search");
      failedQueryIndex = undefined;
    }
    assert.equal(documentProvider.invocations, EXPECTED_BATCH_SIZES.length);
    assert.equal(documentProvider.successfulCalls, EXPECTED_BATCH_SIZES.length);
    assert.equal(documentProvider.successfulChunks, EXPECTED_CHUNKS);
    assert.equal(documentProvider.forwardedChunks, EXPECTED_CHUNKS);
    assert.equal(queryProvider.invocations, APPROVED_LIVE_QUESTIONS.length);
    assert.equal(queryProvider.forwardedCalls, APPROVED_LIVE_QUESTIONS.length);
    assert.equal(queryProvider.successfulCalls, APPROVED_LIVE_QUESTIONS.length);
    assert.equal(queryProvider.documentEmbeddingAttempts, 0);

    stage = "complete";
    completedStages.push("complete");
    console.log(`Model / dimensions: ${EMBEDDING_MODEL} / ${EMBEDDING_DIMENSIONS}; task types: RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY`);
    console.log(`Loaded files / source Documents / heading sections / final chunks: ${knowledgeBase.stats.loadedFileCount} / ${knowledgeBase.stats.sourceDocumentCount} / ${knowledgeBase.stats.headingSectionCount} / ${knowledgeBase.stats.finalChunkCount}`);
    console.log(`Embedded Documents / submitted vectors: ${knowledgeBase.stats.embeddedDocumentCount} / ${knowledgeBase.stats.submittedVectorCount}`);
    console.log(`Initialization duration: ${initializationDurationMs.toFixed(2)} ms`);
    console.log(`Document provider attempted / forwarded / fulfilled calls: ${documentProvider.invocations} / ${documentProvider.forwardedBatches} / ${documentProvider.successfulCalls}; validated embeddings: ${validatedEmbeddingCount}`);
    console.log(`Query provider attempted / forwarded / fulfilled calls: ${queryProvider.invocations} / ${queryProvider.forwardedCalls} / ${queryProvider.successfulCalls}`);
    for (const search of searchResults) {
      console.log(`Question search (${search.durationMs.toFixed(2)} ms; Top-3 count ${search.results.length}): ${search.question.text}`);
      for (const [document, score] of search.results) {
        console.log(`  ${document.metadata.source} · ${(document.metadata.headingPath as string[]).join(" / ")} · ${score.toFixed(8)}`);
      }
      console.log(`  Expected source ${search.question.expectedSource ?? "none (unrelated)"}; rank ${search.matchingRank ?? "not in Top-3"}`);
    }
    console.log("Application-level calls are not HTTP request or retry counts. Fulfilled provider promises are not independently verified HTTP successes. Approved earlier requests cannot be undone if a later batch fails.");
    console.log("No similarity threshold is used; five questions do not establish comprehensive retrieval quality.");
  } catch (error) {
    if (error instanceof DocumentEmbeddingServiceError) stage = "document-embedding";
    const diagnostic = createLiveFailureDiagnostic({
      stage,
      error,
      startedAt,
      now: performance.now(),
      completedStages,
      documentProvider,
      queryProvider,
      validatedEmbeddingCount,
      failedQueryIndex,
      guardRejected: documentProvider?.lastGuardRejected,
    });
    console.error(formatLiveFailureDiagnostic(diagnostic));
    process.exitCode = 1;
  }
}

const invokedPath = process.argv[1] ? path.resolve(process.argv[1]) : "";
if (invokedPath === fileURLToPath(import.meta.url)) {
  void runLiveKnowledgeBaseExperiment();
}
