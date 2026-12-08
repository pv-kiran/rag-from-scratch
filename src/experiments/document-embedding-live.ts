import assert from "node:assert/strict";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import {
  DocumentEmbeddingServiceError,
  embedDocumentsInBatches,
  type EmbeddingProgress,
  type EmbeddingProvider,
} from "../document-embedding-service.js";
import { createGoogleEmbeddings, EMBEDDING_DIMENSIONS, EMBEDDING_MODEL, TaskType } from "../embeddings.js";
import { calculateVectorMagnitude, validateEmbeddingVectors } from "../vector-utils.js";
import {
  assertExactFileList,
  listRelativeFiles,
  prepareDocumentChunks,
  projectRootFromCompiledExperiment,
} from "./document-embedding-integration.js";

export const SYNTHETIC_FIXTURE_FILES = [
  "flex-layout.md",
  "grid-layout.md",
  "responsive-layout.md",
  "typography.md",
];

const APPLICATION_BATCH_SIZE = 5;
const EXPECTED_CHUNK_COUNT = 12;

export function validateLiveArguments(args: readonly string[]): void {
  if (args.length !== 0) {
    throw new Error("The live synthetic experiment does not accept command-line arguments.");
  }
}

async function runLiveSyntheticIntegration(): Promise<void> {
  validateLiveArguments(process.argv.slice(2));

  const projectRoot = projectRootFromCompiledExperiment();
  const fixtureDirectory = path.join(projectRoot, "tests", "fixtures", "synthetic-layout-docs");
  const diskFiles = await listRelativeFiles(fixtureDirectory);
  assertExactFileList(diskFiles, SYNTHETIC_FIXTURE_FILES, "Synthetic fixture");

  const prepared = await prepareDocumentChunks(fixtureDirectory);
  assertExactFileList(prepared.files.map((file) => file.path), SYNTHETIC_FIXTURE_FILES, "Loaded synthetic fixture");
  assert.equal(prepared.files.length, 4);
  assert.equal(prepared.documents.length, 4);
  assert.equal(prepared.headingChunks.length, EXPECTED_CHUNK_COUNT);
  assert.equal(prepared.chunks.length, EXPECTED_CHUNK_COUNT);
  assert.ok(
    prepared.chunks.every((chunk) =>
      chunk.pageContent.split(/\r?\n/).some((line) => line.trim().length > 0 && !/^ {0,3}#{1,6}\s/.test(line)),
    ),
    "Each synthetic chunk must contain meaningful prose beyond its heading.",
  );

  // Client construction occurs only after the exact synthetic file set and 12 chunks are verified.
  const client = createGoogleEmbeddings(TaskType.RETRIEVAL_DOCUMENT);
  const batchSizes: number[] = [];
  const provider: EmbeddingProvider = {
    async embedDocuments(texts: string[]): Promise<number[][]> {
      batchSizes.push(texts.length);
      return client.embedDocuments(texts);
    },
  };

  const progressEvents: EmbeddingProgress[] = [];
  const serviceBatchTimes: number[] = [];
  let previousProgressAt = performance.now();
  const serviceStarted = previousProgressAt;
  const embedded = await embedDocumentsInBatches(prepared.chunks, provider, {
    batchSize: APPLICATION_BATCH_SIZE,
    expectedDimensions: EMBEDDING_DIMENSIONS,
    onProgress: (progress) => {
      const now = performance.now();
      serviceBatchTimes.push(now - previousProgressAt);
      previousProgressAt = now;
      progressEvents.push({ ...progress });
    },
  });
  const totalServiceTime = performance.now() - serviceStarted;

  assert.deepEqual(batchSizes, [5, 5, 2]);
  assert.deepEqual(
    progressEvents.map((progress) => [progress.completedDocuments, progress.completedBatches]),
    [[5, 1], [10, 2], [12, 3]],
  );
  assert.equal(embedded.length, EXPECTED_CHUNK_COUNT);
  assert.equal(validateEmbeddingVectors(embedded.map((item) => item.embedding), EXPECTED_CHUNK_COUNT), EMBEDDING_DIMENSIONS);
  assert.ok(embedded.every((item) => item.embedding.every(Number.isFinite)));
  assert.ok(embedded.every((item) => calculateVectorMagnitude(item.embedding) > 0));

  for (const [index, item] of embedded.entries()) {
    const original = prepared.chunks[index];
    assert.ok(original);
    assert.equal(item.document, original);
    assert.equal(item.document.metadata, original.metadata);
    assert.equal(item.document.pageContent, original.pageContent);
    assert.equal(item.document.metadata.source, prepared.files.find((file) => file.path === item.document.metadata.source)?.path);
  }

  console.log("Live document embedding integration (synthetic fixtures only)");
  console.log(`Model / task / dimensions: ${EMBEDDING_MODEL} / RETRIEVAL_DOCUMENT / ${EMBEDDING_DIMENSIONS}`);
  console.log("Synthetic Markdown files / Documents / heading chunks / final chunks: 4 / 4 / 12 / 12");
  console.log(`Application batch sizes: ${batchSizes.join(", ")}`);
  progressEvents.forEach((progress, index) => {
    console.log(
      `Progress ${index + 1}: ${progress.completedDocuments}/${progress.totalDocuments} documents (${progress.completedBatches}/${progress.totalBatches} batches); service batch elapsed ${serviceBatchTimes[index]?.toFixed(2)} ms`,
    );
  });
  console.log(`Returned vectors / dimensions: ${embedded.length} / ${EMBEDDING_DIMENSIONS}`);
  console.log(`All values finite / all magnitudes non-zero: true / true`);
  console.log("Document identity, order, source metadata and prepared content association: verified 12/12");
  console.log(`Total service elapsed: ${totalServiceTime.toFixed(2)} ms`);
  console.log("Batch elapsed includes provider work and service validation; it is not an individual HTTP request timing.");
  console.log("Complete vectors and document content are not printed or persisted.");
}

const invokedPath = process.argv[1] ? path.resolve(process.argv[1]) : "";
if (invokedPath === fileURLToPath(import.meta.url)) {
  runLiveSyntheticIntegration().catch((error: unknown) => {
    if (error instanceof DocumentEmbeddingServiceError) {
      console.error(error.message);
    } else {
      console.error("Live synthetic integration failed; provider details and document content were suppressed.");
    }
    process.exitCode = 1;
  });
}
