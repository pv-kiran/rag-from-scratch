import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { Document } from "@langchain/core/documents";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import {
  deterministicFourDimensionalVector,
} from "../dist/experiments/document-embedding-integration.js";
import {
  APPROVED_LIVE_QUESTIONS,
  preflightSyntheticFixtureDirectory,
  SYNTHETIC_FIXTURE_FILES,
  validateLiveArguments,
  validatePreparedSyntheticFixture,
  validateSyntheticFixtureFileList,
  validateSyntheticFixtureHashes,
} from "../dist/experiments/synthetic-fixture-safety.js";
import {
  compareSearchWithManual,
  createCountingFakeDocumentProvider,
  createCountingFakeQueryProvider,
  createGuardedDocumentProvider,
  createGuardedQueryProvider,
  stableRecordIdentifier,
  verifyStoredRecords,
} from "../dist/experiments/knowledge-base-experiment-support.js";

const fixtureDirectory = fileURLToPath(new URL("./fixtures/synthetic-layout-docs/", import.meta.url));

test("counting fake document and query providers use deterministic four-dimensional vectors", async () => {
  const documentProvider = createCountingFakeDocumentProvider();
  const queryProvider = createCountingFakeQueryProvider();
  const texts = ["synthetic document one", "synthetic document two"];
  const [first, second] = await documentProvider.embedDocuments(texts);
  assert.deepEqual(first, deterministicFourDimensionalVector(texts[0]));
  assert.deepEqual(second, deterministicFourDimensionalVector(texts[1]));
  assert.equal(documentProvider.calls, 1);
  assert.equal(documentProvider.successfulCalls, 1);
  assert.deepEqual(documentProvider.batchSizes, [2]);
  assert.equal(documentProvider.submittedDocuments, 2);
  assert.deepEqual(await queryProvider.embedQuery("approved synthetic query"), deterministicFourDimensionalVector("approved synthetic query"));
  assert.equal(queryProvider.queryCalls, 1);
  assert.equal(queryProvider.successfulCalls, 1);
  assert.equal(queryProvider.documentEmbeddingCalls, 0);
});

test("stored record verification uses stable chunk and part identifiers and checks vector association", async () => {
  const provider = createCountingFakeQueryProvider();
  const store = new MemoryVectorStore(provider);
  const documents = [
    new Document({ pageContent: "first text", metadata: { source: "one.md", headingPath: ["First"], chunkIndex: 0, partIndex: 0 } }),
    new Document({ pageContent: "second text", metadata: { source: "one.md", headingPath: ["First"], chunkIndex: 0, partIndex: 1 } }),
  ];
  await store.addVectors(documents.map((document) => deterministicFourDimensionalVector(document.pageContent)), documents);
  assert.equal(verifyStoredRecords(store, 2), 2);
  assert.notEqual(stableRecordIdentifier(documents[0].metadata), stableRecordIdentifier(documents[1].metadata));
});

test("manual cosine comparison accepts tied Top-K candidates but retains a strictly higher result", async () => {
  const store = new MemoryVectorStore(createCountingFakeQueryProvider());
  const documents = ["highest", "tie a", "tie b"].map((text, chunkIndex) => new Document({
    pageContent: text,
    metadata: { source: "tie-fixture.md", headingPath: [text], chunkIndex, partIndex: 0 },
  }));
  await store.addVectors([[1, 0], [0, 1], [0, -1]], documents);
  const result = await store.similaritySearchVectorWithScore([1, 0], 2);
  const comparison = compareSearchWithManual(store, [1, 0], result, 2);
  assert.equal(comparison.scoreAgreement, true);
  assert.equal(comparison.rankingAgreement, true);
  assert.equal(comparison.maxAbsoluteScoreDifference, 0);
  assert.equal(comparison.tiedBoundaryCandidateCount, 2);
  assert.ok(result.some(([document]) => document.pageContent === "highest"));

  await store.addVectors([[1, 0], [1, 0]], [
    new Document({ pageContent: "exact tie one", metadata: { source: "ties.md", headingPath: [], chunkIndex: 0, partIndex: 0 } }),
    new Document({ pageContent: "exact tie two", metadata: { source: "ties.md", headingPath: [], chunkIndex: 1, partIndex: 0 } }),
  ]);
  const full = await store.similaritySearchVectorWithScore([1, 0], 5);
  assert.equal(compareSearchWithManual(store, [1, 0], full, 5).scoreAgreement, true);
});

test("fixture allowlist, raw-byte hashes, fixed chunk counts and argument restrictions fail closed", async () => {
  validateSyntheticFixtureFileList(SYNTHETIC_FIXTURE_FILES);
  assert.throws(() => validateSyntheticFixtureFileList([...SYNTHETIC_FIXTURE_FILES, "unexpected.md"]), /did not match/);
  const rawFiles = await Promise.all(SYNTHETIC_FIXTURE_FILES.map(async (name) => ({
    path: name,
    bytes: await readFile(path.join(fixtureDirectory, name)),
  })));
  assert.doesNotThrow(() => validateSyntheticFixtureHashes(rawFiles));
  const altered = rawFiles.map((file, index) => index === 0
    ? { path: file.path, bytes: Buffer.from(`${file.bytes.toString("utf8")} altered`) }
    : file);
  assert.throws(() => validateSyntheticFixtureHashes(altered), /integrity check failed/);
  assert.throws(() => validateSyntheticFixtureHashes(rawFiles.slice(1)), /did not match/);
  assert.doesNotThrow(() => validateLiveArguments([]));
  assert.throws(() => validateLiveArguments(["docs/tailwind-v4"]), /does not accept command-line arguments/);

  const prepared = await preflightSyntheticFixtureDirectory(fixtureDirectory);
  assert.doesNotThrow(() => validatePreparedSyntheticFixture(prepared));
  assert.throws(() => validatePreparedSyntheticFixture({ ...prepared, chunks: prepared.chunks.slice(0, 11) }), /4 Documents and 12 chunks/);
  assert.equal(APPROVED_LIVE_QUESTIONS.length, 5);
  assert.equal(APPROVED_LIVE_QUESTIONS[4].expectedSource, undefined);
});

test("guarded document provider rejects changed, reordered, repeated, skipped, and extra batches before forwarding", async () => {
  const expected = Array.from({ length: 12 }, (_, index) => `approved chunk ${index + 1}`);
  const forwardCalls = [];
  const underlying = { async embedDocuments(texts) { forwardCalls.push([...texts]); return texts.map(() => [1, 2, 3, 4]); } };

  for (const badBatch of [
    ["changed", ...expected.slice(1, 5)],
    [expected[1], expected[0], ...expected.slice(2, 5)],
    [expected[0], expected[0], ...expected.slice(2, 5)],
    expected.slice(1, 6),
    expected.slice(0, 4),
    expected.slice(0, 6),
    [...expected.slice(0, 5), "extra chunk"],
  ]) {
    const guard = createGuardedDocumentProvider(expected, [5, 5, 2], underlying);
    await assert.rejects(guard.embedDocuments(badBatch), /Guard rejected/);
    assert.equal(guard.forwardedChunks, 0);
    assert.equal(guard.successfulChunks, 0);
  }
  assert.deepEqual(forwardCalls, []);
});

test("guarded document provider validates successful 5, 5, 2 batches and does not advance on provider failure", async () => {
  const expected = Array.from({ length: 12 }, (_, index) => `approved chunk ${index + 1}`);
  let underlyingCalls = 0;
  const underlying = {
    async embedDocuments(texts) {
      underlyingCalls += 1;
      if (underlyingCalls === 1) throw new Error("synthetic downstream failure");
      return texts.map(() => [1, 2, 3, 4]);
    },
  };
  const guard = createGuardedDocumentProvider(expected, [5, 5, 2], underlying);
  await assert.rejects(guard.embedDocuments(expected.slice(0, 5)), /synthetic downstream failure/);
  assert.equal(guard.successfulCalls, 0);
  assert.equal(guard.successfulChunks, 0);
  assert.equal(guard.forwardedChunks, 5);
  await guard.embedDocuments(expected.slice(0, 5));
  await guard.embedDocuments(expected.slice(5, 10));
  await guard.embedDocuments(expected.slice(10));
  guard.assertComplete();
  assert.equal(guard.successfulCalls, 3);
  assert.equal(guard.successfulChunks, 12);
  assert.equal(guard.forwardedChunks, 17, "failed downstream request remains a forwarded attempt");
});

test("query guard forwards only approved questions and rejects document embedding", async () => {
  const allowed = APPROVED_LIVE_QUESTIONS.map((question) => question.text);
  const calls = [];
  const underlying = { async embedQuery(text) { calls.push(text); return [1, 2, 3, 4]; } };
  const guard = createGuardedQueryProvider(allowed, underlying);
  await assert.rejects(guard.embedQuery("unapproved question"), /unapproved synthetic query/);
  assert.equal(guard.forwardedCalls, 0);
  assert.deepEqual(calls, []);
  await guard.embedQuery(allowed[0]);
  assert.equal(guard.invocations, 2);
  assert.equal(guard.forwardedCalls, 1);
  assert.equal(guard.successfulCalls, 1);
  await assert.rejects(guard.embedDocuments(["document text"]), /rejected document embedding/);
  assert.equal(guard.documentEmbeddingAttempts, 1);
  assert.deepEqual(calls, [allowed[0]]);
});

test("offline experiment entry point and support helpers do not import Gemini", async () => {
  const offlinePath = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../src/experiments/knowledge-base-offline.ts");
  const safetyPath = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../src/experiments/synthetic-fixture-safety.ts");
  const source = `${await readFile(offlinePath, "utf8")}\n${await readFile(safetyPath, "utf8")}`;
  assert.doesNotMatch(source, /@langchain\/google-genai|createGoogleEmbeddings/);
});
