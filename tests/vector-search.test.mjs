import assert from "node:assert/strict";
import test from "node:test";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import {
  createSearchDocuments,
  createSearchProvider,
  createSearchScenario,
  QUERY_VECTORS,
  runVectorSearchExperiment,
} from "../dist/experiments/vector-search-experiment.js";
import { rankDocumentsByCosineSimilarity } from "../dist/similarity.js";

const TOLERANCE = 1e-9;
const ids = (documents) => documents.map((document) => document.metadata.recordKey);
const close = (actual, expected) => assert.ok(Math.abs(actual - expected) <= TOLERANCE, `${actual} differs from ${expected}`);

test("three search methods agree on ordered records, content, metadata, scores, and provider calls", async () => {
  const result = await runVectorSearchExperiment();
  const expectedIds = ["grid-layout", "flexbox-layout", "typography"];
  assert.deepEqual(ids(result.textResults), expectedIds);
  assert.deepEqual(ids(result.scoredResults.map(([document]) => document)), expectedIds);
  assert.deepEqual(ids(result.vectorResults.map(([document]) => document)), expectedIds);
  for (const document of result.textResults) {
    const source = createSearchDocuments().find((item) => item.metadata.recordKey === document.metadata.recordKey);
    assert.equal(document.pageContent, source.pageContent);
    assert.deepEqual(document.metadata, source.metadata);
  }
  result.scoredResults.forEach(([, score], index) => close(score, result.vectorResults[index][1]));
  assert.deepEqual([result.textCalls, result.scoredCalls, result.vectorCalls], [
    { query: 1, documents: 0 }, { query: 1, documents: 0 }, { query: 0, documents: 0 },
  ]);
  assert.equal(result.cumulativeCalls.query, 8);
  assert.equal(result.cumulativeCalls.documents, 0);
});

test("manual cosine scores and non-tied rankings agree for all four query vectors", async () => {
  const result = await runVectorSearchExperiment();
  for (const ranking of result.rankings) {
    assert.ok(ranking.maxDifference <= TOLERANCE, `${ranking.name} max difference ${ranking.maxDifference}`);
    assert.equal(ranking.rankingAgreement, true, `${ranking.name} ranking differs`);
    assert.deepEqual(ranking.actual.map((item) => item.id), ranking.expected.map((item) => item.id));
  }
});

test("non-tied rankings are independent of insertion order", async () => {
  const expected = ["grid-layout", "flexbox-layout", "typography"];
  for (const order of [[0, 1, 2], [2, 1, 0]]) {
    const scenario = await createSearchScenario(order);
    const found = await scenario.store.similaritySearchVectorWithScore([...QUERY_VECTORS["Grid-related"]], 3);
    assert.deepEqual(ids(found.map(([document]) => document)), expected);
  }
});

test("Top-K counts, default K, empty stores, and raw invalid K behavior match installed implementation", async () => {
  const scenario = await createSearchScenario();
  const query = [...QUERY_VECTORS["Grid-related"]];
  for (const [k, count] of [[1, 1], [2, 2], [3, 3], [5, 3]]) {
    assert.equal((await scenario.store.similaritySearchVectorWithScore(query, k)).length, count);
  }
  assert.equal((await scenario.store.similaritySearch("Grid-related")).length, 3);
  assert.equal((await scenario.store.similaritySearchWithScore("Grid-related")).length, 3);
  const expectedInvalidCounts = new Map([[0, 0], [-1, 2], [1.5, 1], [Number.NaN, 0], [Number.POSITIVE_INFINITY, 3]]);
  for (const [k, count] of expectedInvalidCounts) assert.equal((await scenario.store.similaritySearchVectorWithScore(query, k)).length, count);

  const empty = await createSearchScenario([]);
  assert.deepEqual(await empty.store.similaritySearch("Grid-related"), []);
  assert.deepEqual(await empty.store.similaritySearchWithScore("Grid-related"), []);
  assert.deepEqual(await empty.store.similaritySearchVectorWithScore(query, 3), []);
  assert.equal(empty.provider.embedQueryCalls, 2, "both text searches embed even when the store is empty");
});

test("metadata predicates filter before ranking and Top-K and preserve selected Documents", async () => {
  const { store } = await createSearchScenario();
  const query = "Grid-related";
  const layout = await store.similaritySearchWithScore(query, 5, (document) => document.metadata.category === "layout");
  const typography = await store.similaritySearchWithScore(query, 5, (document) => document.metadata.category === "typography");
  const missing = await store.similaritySearchWithScore(query, 5, (document) => document.metadata.category === "missing");
  assert.deepEqual(ids(layout.map(([document]) => document)), ["grid-layout", "flexbox-layout"]);
  assert.deepEqual(ids(typography.map(([document]) => document)), ["typography"]);
  assert.deepEqual(missing, []);
  const excludeHighest = await store.similaritySearchWithScore(query, 2, (document) => document.metadata.recordKey !== "grid-layout");
  assert.deepEqual(ids(excludeHighest.map(([document]) => document)), ["flexbox-layout", "typography"]);
  for (const [document] of [...layout, ...typography]) {
    const original = createSearchDocuments().find((item) => item.metadata.recordKey === document.metadata.recordKey);
    assert.equal(document.pageContent, original.pageContent);
    assert.deepEqual(document.metadata, original.metadata);
  }
});

test("negative unrelated-query scores still return all nearest neighbors", async () => {
  const { store } = await createSearchScenario();
  const results = await store.similaritySearchVectorWithScore([...QUERY_VECTORS.Unrelated], 3);
  assert.equal(results.length, 3);
  assert.ok(results.every(([, score]) => score < 0));
  assert.deepEqual(ids(results.map(([document]) => document)), ["typography", "grid-layout", "flexbox-layout"]);
});

test("exact ties retain full-result membership and scores without requiring tie order", async () => {
  const documents = createSearchDocuments();
  const store = new MemoryVectorStore(createSearchProvider());
  await store.addVectors(documents.map(() => [1, 0, 0]), documents);
  const full = await store.similaritySearchVectorWithScore([1, 0, 0], 3);
  assert.deepEqual(new Set(ids(full.map(([document]) => document))), new Set(["grid-layout", "flexbox-layout", "typography"]));
  assert.equal(new Set(ids(full.map(([document]) => document))).size, 3);
  full.forEach(([, score]) => assert.equal(score, 1));
  const top = await store.similaritySearchVectorWithScore([1, 0, 0], 1);
  assert.equal(top.length, 1);
  assert.ok(["grid-layout", "flexbox-layout", "typography"].includes(top[0][0].metadata.recordKey));
  assert.equal(top[0][1], 1);

  const boundaryStore = new MemoryVectorStore(createSearchProvider());
  await boundaryStore.addVectors([[1, 0, 0], [0, 1, 0], [0, 1, 0]], documents);
  const boundary = await boundaryStore.similaritySearchVectorWithScore([1, 0, 0], 2);
  assert.ok(ids(boundary.map(([document]) => document)).includes("grid-layout"), "strictly highest record must remain in Top-K");
  assert.equal(boundary.length, 2);
  assert.ok(boundary.some(([, score]) => score === 1));
  assert.ok(boundary.every(([, score]) => score === 0 || score === 1));
});
