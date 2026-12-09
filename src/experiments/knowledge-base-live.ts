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
  createGuardedDocumentProvider,
  createGuardedQueryProvider,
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
  validateLiveArguments(process.argv.slice(2));
  const fixtureDirectory = path.join(projectRootFromCompiledExperiment(), "tests", "fixtures", "synthetic-layout-docs");

  // Validate the exact names, raw-byte SHA-256 values, content and chunk baseline before client construction.
  const prepared = await preflightSyntheticFixtureDirectory(fixtureDirectory);
  verifyQuestionSupport(prepared);
  assert.equal(prepared.files.length, 4);
  assert.equal(prepared.chunks.length, EXPECTED_CHUNKS);
  const approvedChunkTexts = prepared.chunks.map((chunk) => chunk.pageContent);

  const documentClient = createGoogleEmbeddings(TaskType.RETRIEVAL_DOCUMENT);
  const queryClient = createGoogleEmbeddings(TaskType.RETRIEVAL_QUERY);
  const documentProvider = createGuardedDocumentProvider(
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
  const queryProvider = createGuardedQueryProvider(
    APPROVED_LIVE_QUESTIONS.map((question) => question.text),
    { embedQuery: (question) => queryClient.embedQuery(question) },
  );

  const initializationStarted = performance.now();
  const knowledgeBase = await initializeKnowledgeBase(fixtureDirectory, {
    documentEmbeddingProvider: documentProvider,
    queryEmbeddingProvider: queryProvider,
    expectedDimensions: EMBEDDING_DIMENSIONS,
    batchSize: 5,
  });
  const initializationDurationMs = performance.now() - initializationStarted;
  documentProvider.assertComplete();
  assert.deepEqual(documentProvider.successfulBatchSizes, EXPECTED_BATCH_SIZES);
  assert.equal(knowledgeBase.stats.loadedFileCount, 4);
  assert.equal(knowledgeBase.stats.sourceDocumentCount, 4);
  assert.equal(knowledgeBase.stats.finalChunkCount, EXPECTED_CHUNKS);
  assert.equal(knowledgeBase.stats.submittedVectorCount, EXPECTED_CHUNKS);
  assert.equal(queryProvider.invocations, 0, "Initialization must not embed a query.");

  const searchResults = [];
  for (const question of APPROVED_LIVE_QUESTIONS) {
    const started = performance.now();
    const results = await knowledgeBase.store.similaritySearchWithScore(question.text, 3);
    const durationMs = performance.now() - started;
    assert.ok(results.length > 0, "Similarity search should return nearest neighbors, including for the unrelated question.");
    const matchingIndex = question.expectedSource === undefined
      ? -1
      : results.findIndex(([document]) => document.metadata.source === question.expectedSource);
    searchResults.push({ question, durationMs, results, matchingRank: matchingIndex < 0 ? undefined : matchingIndex + 1 });
  }
  assert.equal(documentProvider.invocations, EXPECTED_BATCH_SIZES.length);
  assert.equal(documentProvider.successfulCalls, EXPECTED_BATCH_SIZES.length);
  assert.equal(documentProvider.successfulChunks, EXPECTED_CHUNKS);
  assert.equal(documentProvider.forwardedChunks, EXPECTED_CHUNKS);
  assert.equal(queryProvider.invocations, APPROVED_LIVE_QUESTIONS.length);
  assert.equal(queryProvider.forwardedCalls, APPROVED_LIVE_QUESTIONS.length);
  assert.equal(queryProvider.successfulCalls, APPROVED_LIVE_QUESTIONS.length);
  assert.equal(queryProvider.documentEmbeddingAttempts, 0);

  console.log("Live knowledge base integration prepared; this command should only run after separate live approval.");
  console.log(`Model / dimensions: ${EMBEDDING_MODEL} / ${EMBEDDING_DIMENSIONS}; task types: RETRIEVAL_DOCUMENT / RETRIEVAL_QUERY`);
  console.log(`Verified files / chunks / submitted vectors: ${knowledgeBase.stats.loadedFileCount} / ${knowledgeBase.stats.finalChunkCount} / ${knowledgeBase.stats.submittedVectorCount}`);
  console.log(`Initialization duration: ${initializationDurationMs.toFixed(2)} ms`);
  console.log(`Document provider calls: ${documentProvider.invocations}; successful results: ${documentProvider.successfulCalls}; forwarded approved chunks: ${documentProvider.forwardedChunks}; batches: ${documentProvider.successfulBatchSizes.join(", ")}`);
  console.log(`Query provider invocations / successful results: ${queryProvider.invocations} / ${queryProvider.successfulCalls}; document embedding attempts through query provider: ${queryProvider.documentEmbeddingAttempts}`);
  for (const search of searchResults) {
    console.log(`Question search (${search.durationMs.toFixed(2)} ms; Top-3 count ${search.results.length}): ${search.question.text}`);
    for (const [document, score] of search.results) {
      console.log(`  ${document.metadata.source} · ${(document.metadata.headingPath as string[]).join(" / ")} · ${score.toFixed(8)}`);
    }
    console.log(`  Expected source ${search.question.expectedSource ?? "none (unrelated)"}; rank ${search.matchingRank ?? "not in Top-3"}`);
  }
  console.log("Application-level provider calls are not an HTTP request or retry count. Approved earlier requests cannot be undone if a later batch fails.");
  console.log("No similarity threshold is used; five questions do not establish comprehensive retrieval quality.");
}

const invokedPath = process.argv[1] ? path.resolve(process.argv[1]) : "";
if (invokedPath === fileURLToPath(import.meta.url)) {
  runLiveKnowledgeBaseExperiment().catch((error: unknown) => {
    if (error instanceof DocumentEmbeddingServiceError) console.error(error.message);
    else console.error("Live knowledge base experiment failed; provider details, credentials, vectors, and document content were suppressed.");
    process.exitCode = 1;
  });
}
