import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { performance } from "node:perf_hooks";
import {
  DocumentEmbeddingServiceError,
  embedDocumentsInBatches,
  type EmbeddingProgress,
} from "../document-embedding-service.js";
import { calculateVectorMagnitude, validateEmbeddingVectors } from "../vector-utils.js";
import {
  assertExactFileList,
  createDeterministicFakeProvider,
  deterministicFourDimensionalVector,
  listRelativeFiles,
  prepareDocumentChunks,
  projectRootFromCompiledExperiment,
} from "./document-embedding-integration.js";

interface DatasetManifest {
  fileCount: number;
  selectedFilenames: string[];
  upstreamCommitSha: string;
}

const EXPECTED_BASELINE = {
  sourceFiles: 56,
  documents: 56,
  headingChunks: 563,
  finalChunks: 1246,
  batchSize: 20,
  vectorDimensions: 4,
};

function sameVector(left: readonly number[], right: readonly number[]): boolean {
  return left.length === right.length && left.every((value, index) => value === right[index]);
}

function verifyProgress(events: readonly EmbeddingProgress[], totalDocuments: number): void {
  const totalBatches = Math.ceil(totalDocuments / EXPECTED_BASELINE.batchSize);
  assert.equal(events.length, totalBatches, "Progress callback count must equal application batch count.");

  events.forEach((event, index) => {
    const expectedCompleted = Math.min((index + 1) * EXPECTED_BASELINE.batchSize, totalDocuments);
    assert.deepEqual(event, {
      completedDocuments: expectedCompleted,
      totalDocuments,
      completedBatches: index + 1,
      totalBatches,
    });
  });
}

async function runOfflineIntegration(): Promise<void> {
  const started = performance.now();
  const projectRoot = projectRootFromCompiledExperiment();
  const datasetDirectory = path.join(projectRoot, "docs", "tailwind-v4");
  const manifestPath = path.join(projectRoot, "dataset-manifest.json");
  const manifest = JSON.parse(await readFile(manifestPath, "utf8")) as DatasetManifest;

  assert.equal(manifest.fileCount, EXPECTED_BASELINE.sourceFiles);
  assert.equal(manifest.selectedFilenames.length, EXPECTED_BASELINE.sourceFiles);
  assert.ok(manifest.upstreamCommitSha.length > 0, "The dataset manifest must identify its pinned upstream commit.");
  assertExactFileList(await listRelativeFiles(datasetDirectory), manifest.selectedFilenames, "Pinned dataset");

  const prepared = await prepareDocumentChunks(datasetDirectory);
  assertExactFileList(prepared.files.map((file) => file.path), manifest.selectedFilenames, "Loaded dataset");
  assert.equal(prepared.files.length, EXPECTED_BASELINE.sourceFiles);
  assert.equal(prepared.documents.length, EXPECTED_BASELINE.documents);
  assert.equal(prepared.headingChunks.length, EXPECTED_BASELINE.headingChunks);
  assert.equal(prepared.chunks.length, EXPECTED_BASELINE.finalChunks);

  const provider = createDeterministicFakeProvider();
  const progressEvents: EmbeddingProgress[] = [];
  const embedded = await embedDocumentsInBatches(prepared.chunks, provider, {
    batchSize: EXPECTED_BASELINE.batchSize,
    expectedDimensions: EXPECTED_BASELINE.vectorDimensions,
    onProgress: (progress) => {
      progressEvents.push({ ...progress });
    },
  });

  assert.equal(embedded.length, prepared.chunks.length);
  assert.equal(provider.submittedDocuments, prepared.chunks.length);
  assert.equal(provider.batchSizes.length, 63);
  assert.equal(provider.batchSizes.slice(0, -1).every((size) => size === 20), true);
  assert.equal(provider.batchSizes.at(-1), 6);
  verifyProgress(progressEvents, prepared.chunks.length);
  assert.equal(validateEmbeddingVectors(embedded.map((item) => item.embedding), embedded.length), 4);

  for (const [index, item] of embedded.entries()) {
    const original = prepared.chunks[index];
    assert.ok(original, "Every embedded record must have an original chunk.");
    assert.equal(item.document, original, "The original Document reference and order must be preserved.");
    assert.equal(item.document.metadata, original.metadata, "Metadata identity must be preserved.");
    assert.equal(item.document.pageContent, original.pageContent, "Original pageContent must be preserved.");
    if (!sameVector(item.embedding, deterministicFourDimensionalVector(original.pageContent))) {
      throw new Error(`Vector association verification failed at embedded record ${index + 1}; vector values omitted.`);
    }
    assert.ok(calculateVectorMagnitude(item.embedding) > 0);
  }

  const elapsedMs = performance.now() - started;
  const representativeProgress = [progressEvents[0], progressEvents[31], progressEvents.at(-1)];

  console.log("Offline document embedding integration (deterministic fake provider)");
  console.log(`Pinned dataset source files: ${prepared.files.length}`);
  console.log(`Documents / heading chunks / final chunks: ${prepared.documents.length} / ${prepared.headingChunks.length} / ${prepared.chunks.length}`);
  console.log(`Embedded records / dimensions: ${embedded.length} / 4`);
  console.log(`Application batches: ${provider.batchSizes.length} (62 batches of 20, then 6)`);
  console.log(`Progress verified: ${progressEvents.length} events; representative ${representativeProgress.map((event) => `${event?.completedDocuments}/${event?.totalDocuments} (${event?.completedBatches}/${event?.totalBatches})`).join(", ")}`);
  console.log("Document-vector association, order, content, metadata, finiteness and non-zero magnitude: verified");
  console.log(`External API calls: 0; fake provider batches: ${provider.batchSizes.length}`);
  console.log(`Total offline pipeline and fake embedding time: ${elapsedMs.toFixed(2)} ms`);
}

runOfflineIntegration().catch((error: unknown) => {
  if (error instanceof DocumentEmbeddingServiceError) {
    console.error(error.message);
  } else {
    console.error(error instanceof Error ? error.message : "Offline integration failed; source content omitted.");
  }
  process.exitCode = 1;
});
