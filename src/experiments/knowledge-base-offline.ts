import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import { initializeKnowledgeBase } from "../knowledge-base.js";
import {
  assertExactFileList,
  listRelativeFiles,
  projectRootFromCompiledExperiment,
} from "./document-embedding-integration.js";
import { deterministicFourDimensionalVector } from "./document-embedding-integration.js";
import {
  compareSearchWithManual,
  createCountingFakeDocumentProvider,
  createCountingFakeQueryProvider,
  stableRecordIdentifier,
  verifyStoredRecords,
} from "./knowledge-base-experiment-support.js";

interface DatasetManifest {
  fileCount: number;
  selectedFilenames: string[];
  upstreamCommitSha: string;
}

const EXPECTED = {
  files: 56,
  documents: 56,
  sections: 563,
  chunks: 1246,
  batchSize: 20,
  batches: 63,
  dimensions: 4,
  topK: 5,
};

const QUERY_CASES = [
  "Synthetic verification query for grid columns",
  "Synthetic verification query for flexbox alignment",
  "Synthetic verification query for responsive layout",
  "Synthetic verification query for typography",
] as const;

export async function runOfflineKnowledgeBaseExperiment() {
  const projectRoot = projectRootFromCompiledExperiment();
  const datasetDirectory = path.join(projectRoot, "docs", "tailwind-v4");
  const manifestPath = path.join(projectRoot, "dataset-manifest.json");
  const manifest = JSON.parse(await readFile(manifestPath, "utf8")) as DatasetManifest;
  assert.equal(manifest.fileCount, EXPECTED.files);
  assert.equal(manifest.selectedFilenames.length, EXPECTED.files);
  assert.ok(manifest.upstreamCommitSha.length > 0);
  assertExactFileList(await listRelativeFiles(datasetDirectory), manifest.selectedFilenames, "Pinned dataset");

  const documentProvider = createCountingFakeDocumentProvider();
  const queryProvider = createCountingFakeQueryProvider();
  const initializationStarted = performance.now();
  const knowledgeBase = await initializeKnowledgeBase(datasetDirectory, {
    documentEmbeddingProvider: documentProvider,
    queryEmbeddingProvider: queryProvider,
    expectedDimensions: EXPECTED.dimensions,
    batchSize: EXPECTED.batchSize,
  });
  const initializationDurationMs = performance.now() - initializationStarted;

  assert.deepEqual(knowledgeBase.stats, {
    loadedFileCount: EXPECTED.files,
    sourceDocumentCount: EXPECTED.documents,
    headingSectionCount: EXPECTED.sections,
    finalChunkCount: EXPECTED.chunks,
    embeddedDocumentCount: EXPECTED.chunks,
    submittedVectorCount: EXPECTED.chunks,
  });
  assert.equal(documentProvider.calls, EXPECTED.batches);
  assert.equal(documentProvider.successfulCalls, EXPECTED.batches);
  assert.deepEqual(documentProvider.batchSizes, [...Array(62).fill(20), 6]);
  assert.equal(documentProvider.submittedDocuments, EXPECTED.chunks);
  assert.equal(queryProvider.queryCalls, 0);
  assert.equal(queryProvider.documentEmbeddingCalls, 0);

  const independentlyVerifiedStoredRecords = verifyStoredRecords(knowledgeBase.store, EXPECTED.chunks);
  const expectedSources = new Set(manifest.selectedFilenames);
  for (const record of knowledgeBase.store.memoryVectors) {
    assert.ok(expectedSources.has(String(record.metadata.source)), `Unexpected stored source: ${String(record.metadata.source)}`);
    assert.ok(typeof record.content === "string" && record.content.length > 0);
  }

  const searches = [];
  for (const query of QUERY_CASES) {
    const started = performance.now();
    const results = await knowledgeBase.store.similaritySearchWithScore(query, EXPECTED.topK);
    const durationMs = performance.now() - started;
    const queryVector = deterministicFourDimensionalVector(query);
    // Counter accounting includes the single text-query embedding performed by similaritySearchWithScore().
    assert.equal(queryProvider.queryCalls, searches.length + 1);
    const comparison = compareSearchWithManual(knowledgeBase.store, queryVector, results, EXPECTED.topK);
    assert.equal(comparison.scoreAgreement, true, `${query}: manual score comparison failed; ${JSON.stringify(comparison)}`);
    assert.equal(comparison.rankingAgreement, true, `${query}: manual ranking comparison failed; ${JSON.stringify(comparison)}`);
    searches.push({
      query,
      durationMs,
      resultCount: results.length,
      results: results.map(([document, score]) => ({ id: stableRecordIdentifier(document.metadata), score })),
      comparison,
    });
  }
  assert.equal(queryProvider.queryCalls, QUERY_CASES.length);
  assert.equal(documentProvider.calls, EXPECTED.batches, "Search must not re-embed stored Documents.");
  assert.equal(queryProvider.documentEmbeddingCalls, 0);

  return {
    knowledgeBase,
    initializationDurationMs,
    independentlyVerifiedStoredRecords,
    documentProvider,
    queryProvider,
    searches,
  };
}

async function main(): Promise<void> {
  const result = await runOfflineKnowledgeBaseExperiment();
  console.log("Offline complete knowledge base integration (local pinned corpus, deterministic fake vectors)");
  console.log(`Ingestion files / source Documents / heading sections / final chunks: ${result.knowledgeBase.stats.loadedFileCount} / ${result.knowledgeBase.stats.sourceDocumentCount} / ${result.knowledgeBase.stats.headingSectionCount} / ${result.knowledgeBase.stats.finalChunkCount}`);
  console.log(`Embedded Documents / submitted vectors / independently verified stored records: ${result.knowledgeBase.stats.embeddedDocumentCount} / ${result.knowledgeBase.stats.submittedVectorCount} / ${result.independentlyVerifiedStoredRecords}`);
  console.log(`Document provider calls: ${result.documentProvider.calls} (${result.documentProvider.batchSizes.slice(0, -1).length} batches of 20, then ${result.documentProvider.batchSizes.at(-1)}); successful calls ${result.documentProvider.successfulCalls}; documents ${result.documentProvider.submittedDocuments}`);
  console.log(`Query provider calls during initialization: 0; after four searches: ${result.queryProvider.queryCalls}; search calls: ${result.searches.length}; document embedding calls during search: 0`);
  console.log(`Initialization duration: ${result.initializationDurationMs.toFixed(2)} ms`);
  for (const search of result.searches) {
    console.log(`Search (${search.durationMs.toFixed(2)} ms; ${search.resultCount} results): ${search.query}`);
    console.log(`  ${search.results.map((item) => `${item.id}=${item.score.toFixed(12)}`).join(" | ")}`);
    console.log(`  manual score agreement: ${search.comparison.scoreAgreement}; ranking agreement (ties accepted): ${search.comparison.rankingAgreement}; max |Δ|=${search.comparison.maxAbsoluteScoreDifference}; tied Top-K candidates=${search.comparison.tiedBoundaryCandidateCount}`);
  }
  console.log("Deterministic fake-vector rankings are mechanical checks, not semantic relevance evidence. Corpus text was not transmitted or printed.");
}

const invokedPath = process.argv[1] ? path.resolve(process.argv[1]) : "";
if (invokedPath === fileURLToPath(import.meta.url)) {
  main().catch((error: unknown) => {
    console.error(error instanceof Error ? error.message : "Offline knowledge base experiment failed; source content omitted.");
    process.exitCode = 1;
  });
}
