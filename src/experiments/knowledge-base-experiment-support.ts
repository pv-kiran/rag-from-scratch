import assert from "node:assert/strict";
import type { Document } from "@langchain/core/documents";
import type { EmbeddingsInterface } from "@langchain/core/embeddings";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import type { EmbeddingProvider } from "../document-embedding-service.js";
import { rankDocumentsByCosineSimilarity } from "../similarity.js";
import { deterministicFourDimensionalVector } from "./document-embedding-integration.js";

export const MANUAL_SCORE_TOLERANCE = 1e-9;

export interface CountingFakeDocumentProvider extends EmbeddingProvider {
  calls: number;
  successfulCalls: number;
  batchSizes: number[];
  submittedDocuments: number;
}

export interface CountingFakeQueryProvider extends EmbeddingsInterface<number[]> {
  queryCalls: number;
  successfulCalls: number;
  documentEmbeddingCalls: number;
}

export function createCountingFakeDocumentProvider(): CountingFakeDocumentProvider {
  return {
    calls: 0,
    successfulCalls: 0,
    batchSizes: [],
    submittedDocuments: 0,
    async embedDocuments(texts) {
      this.calls += 1;
      this.batchSizes.push(texts.length);
      this.submittedDocuments += texts.length;
      const vectors = texts.map(deterministicFourDimensionalVector);
      this.successfulCalls += 1;
      return vectors;
    },
  };
}

export function createCountingFakeQueryProvider(): CountingFakeQueryProvider {
  return {
    queryCalls: 0,
    successfulCalls: 0,
    documentEmbeddingCalls: 0,
    async embedDocuments() {
      this.documentEmbeddingCalls += 1;
      throw new Error("Fake query provider does not accept document embedding calls.");
    },
    async embedQuery(text) {
      this.queryCalls += 1;
      const vector = deterministicFourDimensionalVector(text);
      this.successfulCalls += 1;
      return vector;
    },
  };
}

export interface GuardedDocumentProvider extends EmbeddingProvider {
  invocations: number;
  forwardedBatches: number;
  forwardedChunks: number;
  successfulCalls: number;
  successfulChunks: number;
  batchSizes: number[];
  successfulBatchSizes: number[];
  assertComplete(): void;
}

export function createGuardedDocumentProvider(
  expectedTexts: readonly string[],
  expectedBatchSizes: readonly number[],
  provider: EmbeddingProvider,
  beforeForward?: () => void | Promise<void>,
): GuardedDocumentProvider {
  const guard: GuardedDocumentProvider = {
    invocations: 0,
    forwardedBatches: 0,
    forwardedChunks: 0,
    successfulCalls: 0,
    successfulChunks: 0,
    batchSizes: [],
    successfulBatchSizes: [],
    async embedDocuments(texts) {
      this.invocations += 1;
      const batchIndex = this.successfulCalls;
      const expectedSize = expectedBatchSizes[batchIndex];
      const expectedBatch = expectedSize === undefined
        ? []
        : expectedTexts.slice(this.successfulChunks, this.successfulChunks + expectedSize);
      if (expectedSize === undefined || texts.length !== expectedSize || expectedBatch.length !== expectedSize) {
        throw new Error("Guard rejected an unexpected synthetic document batch size.");
      }
      if (texts.some((text, index) => text !== expectedBatch[index])) {
        throw new Error("Guard rejected changed, reordered, repeated, skipped, or additional synthetic chunk text.");
      }
      await beforeForward?.();
      this.batchSizes.push(texts.length);
      this.forwardedBatches += 1;
      this.forwardedChunks += texts.length;
      const vectors = await provider.embedDocuments([...texts]);
      this.successfulCalls += 1;
      this.successfulChunks += texts.length;
      this.successfulBatchSizes.push(texts.length);
      return vectors;
    },
    assertComplete() {
      if (
        this.successfulCalls !== expectedBatchSizes.length ||
        this.successfulChunks !== expectedTexts.length ||
        this.successfulBatchSizes.some((size, index) => size !== expectedBatchSizes[index])
      ) {
        throw new Error("Guarded document provider did not complete the exact approved chunk sequence.");
      }
    },
  };
  return guard;
}

export interface GuardedQueryProvider extends EmbeddingsInterface<number[]> {
  invocations: number;
  forwardedCalls: number;
  successfulCalls: number;
  documentEmbeddingAttempts: number;
}

export function createGuardedQueryProvider(
  approvedQueries: readonly string[],
  provider: Pick<EmbeddingsInterface<number[]>, "embedQuery">,
): GuardedQueryProvider {
  const approved = new Set(approvedQueries);
  return {
    invocations: 0,
    forwardedCalls: 0,
    successfulCalls: 0,
    documentEmbeddingAttempts: 0,
    async embedDocuments() {
      this.documentEmbeddingAttempts += 1;
      throw new Error("Guard rejected document embedding through the query provider.");
    },
    async embedQuery(text) {
      this.invocations += 1;
      if (!approved.has(text)) throw new Error("Guard rejected an unapproved synthetic query.");
      this.forwardedCalls += 1;
      const vector = await provider.embedQuery(text);
      this.successfulCalls += 1;
      return vector;
    },
  };
}

export function stableRecordIdentifier(metadata: Record<string, unknown>): string {
  const source = metadata.source;
  const chunkIndex = metadata.chunkIndex;
  const partIndex = metadata.partIndex;
  if (typeof source !== "string" || typeof chunkIndex !== "number" || typeof partIndex !== "number") {
    throw new Error("Stored chunk is missing stable source, chunkIndex, or partIndex metadata.");
  }
  return `${source}::chunk-${chunkIndex}::part-${partIndex}`;
}

export function verifyStoredRecords(store: MemoryVectorStore, expectedCount: number): number {
  assert.equal(store.memoryVectors.length, expectedCount, "Stored record count must match submitted vectors.");
  const ids = new Set<string>();
  for (const record of store.memoryVectors) {
    assert.ok(record.content.trim().length > 0);
    const id = stableRecordIdentifier(record.metadata);
    assert.equal(ids.has(id), false, `Stable chunk identifier must be unique: ${id}`);
    ids.add(id);
    assert.ok(Array.isArray(record.metadata.headingPath));
    assert.deepEqual(record.embedding, deterministicFourDimensionalVector(record.content));
  }
  return ids.size;
}

export interface ManualSearchComparison {
  storeIds: string[];
  manualEligibleIds: string[];
  maxAbsoluteScoreDifference: number;
  scoreAgreement: boolean;
  rankingAgreement: boolean;
  tiedBoundaryCandidateCount: number;
  orderViolationPairs: number;
  missingStrictlyHigherIds: string[];
}

export function compareSearchWithManual(
  store: MemoryVectorStore,
  queryVector: readonly number[],
  results: readonly [Document, number][],
  k: number,
): ManualSearchComparison {
  const records = store.memoryVectors;
  const manualRanking = rankDocumentsByCosineSimilarity(
    records.map((record) => record.content),
    records.map((record) => record.embedding),
    queryVector,
    records.length,
  );
  const manual = manualRanking.map((item) => ({
    id: stableRecordIdentifier(records[item.documentIndex]!.metadata),
    score: item.cosineSimilarity,
  }));
  const manualById = new Map(manual.map((item) => [item.id, item]));
  const storeIds = results.map(([document]) => stableRecordIdentifier(document.metadata));
  const expectedCount = Math.min(k, records.length);
  let maxAbsoluteScoreDifference = 0;
  let scoreAgreement = results.length === expectedCount;
  let rankingAgreement = results.length === expectedCount && new Set(storeIds).size === storeIds.length;
  let orderViolationPairs = 0;
  const cutoff = manual[expectedCount - 1]?.score;
  const eligible = cutoff === undefined ? [] : manual.filter((item) => item.score >= cutoff - MANUAL_SCORE_TOLERANCE);
  const eligibleIds = new Set(eligible.map((item) => item.id));

  for (const [index, [document, score]] of results.entries()) {
    const id = stableRecordIdentifier(document.metadata);
    const expected = manualById.get(id);
    if (!expected) {
      scoreAgreement = false;
      rankingAgreement = false;
      continue;
    }
    if (!Number.isFinite(score) || !Number.isFinite(expected.score)) scoreAgreement = false;
    maxAbsoluteScoreDifference = Math.max(maxAbsoluteScoreDifference, Math.abs(score - expected.score));
    if (Math.abs(score - expected.score) > MANUAL_SCORE_TOLERANCE) scoreAgreement = false;
    if (!eligibleIds.has(id)) rankingAgreement = false;
    for (let otherIndex = index + 1; otherIndex < results.length; otherIndex += 1) {
      const otherDocument = results[otherIndex]?.[0];
      if (!otherDocument) continue;
      const other = manualById.get(stableRecordIdentifier(otherDocument.metadata));
      if (!other) continue;
      if (other.score - expected.score > MANUAL_SCORE_TOLERANCE) {
        rankingAgreement = false;
        orderViolationPairs += 1;
      }
    }
  }

  const strictlyAboveBoundary = cutoff === undefined
    ? []
    : manual.filter((item) => item.score > cutoff + MANUAL_SCORE_TOLERANCE);
  const missingStrictlyHigherIds = strictlyAboveBoundary.filter((item) => !storeIds.includes(item.id)).map((item) => item.id);
  if (missingStrictlyHigherIds.length > 0) rankingAgreement = false;

  return {
    storeIds,
    manualEligibleIds: eligible.map((item) => item.id),
    maxAbsoluteScoreDifference,
    scoreAgreement,
    rankingAgreement,
    tiedBoundaryCandidateCount: cutoff === undefined
      ? 0
      : manual.filter((item) => Math.abs(item.score - cutoff) <= MANUAL_SCORE_TOLERANCE).length,
    orderViolationPairs,
    missingStrictlyHigherIds,
  };
}
