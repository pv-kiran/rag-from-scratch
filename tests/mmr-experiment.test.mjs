import assert from "node:assert/strict";
import test from "node:test";
import { Document } from "@langchain/core/documents";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import {
  calculateMmrMetrics,
  createMmrScenario,
  MMR_QUESTION,
  MMR_QUERY_VECTOR,
  MMR_RECORDS,
  rankAndSelectMmrReference,
  runMmrExperiment,
} from "../dist/experiments/mmr-experiment.js";

const TOLERANCE = 1e-9;
const close = (actual, expected) => assert.ok(Math.abs(actual - expected) <= TOLERANCE, `${actual} differs from ${expected}`);
const ids = (docs) => docs.map((doc) => doc.metadata.recordKey);

test("approved MMR fixtures are exact, finite, nonzero, and stored with addVectors without embeddings", async () => {
  assert.equal(MMR_RECORDS.length, 8);
  assert.deepEqual(MMR_QUERY_VECTOR, [1, 0, 0, 0]);
  for (const record of MMR_RECORDS) {
    assert.equal(record.vector.length, 4);
    assert.ok(record.vector.every(Number.isFinite));
    assert.ok(Math.hypot(...record.vector) > 0);
  }
  const { store, provider } = await createMmrScenario();
  assert.equal(store.memoryVectors.length, 8);
  assert.deepEqual([provider.embedDocumentsCalls, provider.embedQueryCalls], [0, 0]);
  for (let index = 0; index < MMR_RECORDS.length; index += 1) {
    const stored = store.memoryVectors[index];
    assert.equal(stored.content, MMR_RECORDS[index].content);
    assert.deepEqual(stored.embedding, MMR_RECORDS[index].vector);
    assert.deepEqual(stored.metadata, { recordKey: MMR_RECORDS[index].id, category: MMR_RECORDS[index].category, source: MMR_RECORDS[index].source });
  }
});

test("ordinary similarity baseline returns the approved redundant Top-3 and scores", async () => {
  const result = await runMmrExperiment();
  assert.deepEqual(result.similarity.ids, ["grid-template-columns", "equal-width-grid-columns", "grid-columns-example"]);
  assert.deepEqual(result.similarity.scores.map(({ id }) => id), result.similarity.ids);
  [0.979804059, 0.970728319, 0.950618103].forEach((score, index) => close(result.similarity.scores[index].score, score));
  close(result.similarity.metrics.averageQueryCosine, 0.967050160);
  close(result.similarity.metrics.averagePairwiseCosine, 0.996631205);
  assert.equal(result.similarity.metrics.relevantTopicCoverage.covered, 1);
  assert.deepEqual(result.similarity.calls, { document: 0, query: 1 });
  assert.deepEqual(result.similarity.scoredCalls, { document: 0, query: 1 });
});

test("MMR baseline agrees with independent greedy reference and reports trace scores", async () => {
  const result = await runMmrExperiment();
  const expected = ["grid-template-columns", "responsive-breakpoints", "grid-gap"];
  assert.deepEqual(result.mmrBaseline.ids, expected);
  assert.deepEqual(result.referenceAgreement.mmrIds, result.referenceAgreement.mmrReferenceIds);
  assert.deepEqual(result.mmrBaseline.reference.candidatePool.map(({ id }) => id), MMR_RECORDS.map(({ id }) => id));
  assert.equal(result.mmrBaseline.reference.trace.length, 2);
  assert.equal(result.mmrBaseline.reference.trace[0].winnerId, "responsive-breakpoints");
  assert.equal(result.mmrBaseline.reference.trace[1].winnerId, "grid-gap");
  const round = result.mmrBaseline.reference.trace[0];
  const gridExample = round.candidates.find(({ id }) => id === "grid-columns-example");
  assert.ok(gridExample);
  close(gridExample.queryCosine, 0.950618103);
  close(gridExample.maxRedundancy, 0.993447410);
  close(gridExample.objective, -0.021414654);
  close(result.mmrBaseline.metrics.averageQueryCosine, 0.870951541);
  close(result.mmrBaseline.metrics.averagePairwiseCosine, 0.781917811);
  assert.deepEqual(result.mmrBaseline.calls, { document: 0, query: 1 });
});

test("lambda comparison reproduces the approved relevance-diversity outcomes", async () => {
  const result = await runMmrExperiment();
  const expected = {
    "0": ["grid-template-columns", "font-weight-utilities", "grid-gap"],
    "0.25": ["grid-template-columns", "font-weight-utilities", "mobile-first-grid"],
    "0.5": ["grid-template-columns", "responsive-breakpoints", "grid-gap"],
    "0.75": ["grid-template-columns", "equal-width-grid-columns", "grid-columns-example"],
    "1": ["grid-template-columns", "equal-width-grid-columns", "grid-columns-example"],
  };
  for (const [lambda, idsExpected] of Object.entries(expected)) {
    assert.deepEqual(result.lambdaResults[lambda].metrics.ids, idsExpected);
    assert.deepEqual(result.lambdaResults[lambda].reference.selected.map(({ id }) => id), idsExpected);
    assert.deepEqual(result.lambdaResults[lambda].calls, { document: 0, query: 1 });
  }
  assert.equal(result.lambdaResults["0"].metrics.unrelatedTopicSelected, true);
  assert.equal(result.lambdaResults["0.25"].metrics.unrelatedTopicSelected, true);
  assert.equal(result.lambdaResults["0.5"].metrics.relevantTopicCoverage.covered, 3);
});

test("fetchK limits the candidate pool before greedy MMR selection", async () => {
  const result = await runMmrExperiment();
  assert.deepEqual(result.fetchResults["3"].metrics.ids, ["grid-template-columns", "equal-width-grid-columns", "grid-columns-example"]);
  assert.deepEqual(result.fetchResults["5"].metrics.ids, ["grid-template-columns", "responsive-breakpoints", "equal-width-grid-columns"]);
  assert.deepEqual(result.fetchResults["8"].metrics.ids, ["grid-template-columns", "responsive-breakpoints", "grid-gap"]);
  for (const entry of Object.values(result.fetchResults)) {
    assert.deepEqual(entry.metrics.ids, entry.reference.selected.map(({ id }) => id));
    assert.deepEqual(entry.calls, { document: 0, query: 1 });
  }
});

test("metadata filter excludes grid candidates before constructing the fetchK candidate pool", async () => {
  const result = await runMmrExperiment();
  assert.deepEqual(result.filtering.ids, ["responsive-breakpoints", "grid-gap", "mobile-first-grid"]);
  assert.deepEqual(result.filtering.ids, result.filtering.reference.selected.map(({ id }) => id));
  assert.ok(result.filtering.ids.every((id) => MMR_RECORDS.find((record) => record.id === id).category !== "grid-columns"));
  assert.deepEqual(result.filtering.calls, { document: 0, query: 1 });
});

test("MMR retriever returns Documents with original content and metadata", async () => {
  const { store } = await createMmrScenario();
  const results = await store.asRetriever({ k: 3, searchType: "mmr", searchKwargs: { fetchK: 8, lambda: 0.5 } }).invoke(MMR_QUESTION);
  assert.ok(results.every((doc) => doc instanceof Document));
  for (const doc of results) {
    const original = MMR_RECORDS.find((record) => record.id === doc.metadata.recordKey);
    assert.ok(original);
    assert.equal(doc.pageContent, original.content);
    assert.deepEqual(doc.metadata, { recordKey: original.id, source: original.source, category: original.category });
  }
});

test("reference and metric calculations do not embed and define short-result metrics explicitly", async () => {
  const { provider } = await createMmrScenario();
  const before = { documents: provider.embedDocumentsCalls, queries: provider.embedQueryCalls };
  const reference = rankAndSelectMmrReference({ k: 3, fetchK: 8, lambda: 0.5 });
  const metrics = calculateMmrMetrics(reference.selected.map(({ id }) => id));
  const single = calculateMmrMetrics(["grid-template-columns"]);
  const empty = calculateMmrMetrics([]);
  assert.equal(metrics.averagePairwiseCosine !== null, true);
  assert.equal(single.averagePairwiseCosine, null);
  close(single.averageQueryCosine, 0.9798040587804069);
  assert.equal(empty.averagePairwiseCosine, null);
  assert.equal(empty.averageQueryCosine, null);
  assert.equal(empty.relevantTopicCoverage.covered, 0);
  assert.deepEqual({ documents: provider.embedDocumentsCalls, queries: provider.embedQueryCalls }, before);
});

test("retriever creation, repeated invocation and multiple retrievers reuse the same stored vectors", async () => {
  const result = await runMmrExperiment();
  assert.deepEqual(result.operations.storePopulation, { document: 0, query: 0 });
  assert.deepEqual(result.operations.retrieverCreation, { document: 0, query: 0 });
  assert.deepEqual(result.repeated.first, result.repeated.second);
  assert.deepEqual(result.repeated.calls, { document: 0, query: 2 });
  assert.deepEqual(result.operations.secondRetrieverCreation, { document: 0, query: 0 });
  assert.deepEqual(result.repeated.secondRetrieverCalls, { document: 0, query: 1 });
  assert.equal(result.repeated.storedCount, 8);
  assert.equal(result.cumulativeCalls.document, 0);
  for (const calls of [result.operations.similarity, result.operations.similarityScoredReference, result.operations.mmrBaseline, ...Object.values(result.lambdaResults).map((item) => item.calls), ...Object.values(result.fetchResults).map((item) => item.calls)]) {
    assert.deepEqual(calls, { document: 0, query: 1 });
  }
});

test("edge cases and defaults match the installed implementation", async () => {
  const result = await runMmrExperiment();
  assert.equal(result.edges.k1.length, 1);
  assert.deepEqual(result.edges.k1Calls, { document: 0, query: 1 });
  assert.deepEqual(result.edges.fetchLessThanK, ["grid-template-columns"]);
  assert.deepEqual(result.edges.fetchLessThanKCalls, { document: 0, query: 1 });
  assert.equal(result.edges.kGreaterThanCandidates.length, 3);
  assert.deepEqual(result.edges.kGreaterThanCandidatesCalls, { document: 0, query: 1 });
  assert.equal(result.edges.fetchGreaterThanStore.length, 3);
  assert.deepEqual(result.edges.fetchGreaterThanStoreCalls, { document: 0, query: 1 });
  assert.equal(result.edges.default.k, 4);
  assert.equal(result.edges.default.searchKwargs, undefined);
  assert.equal(result.edges.default.ids.length, 4);
  assert.equal(result.edges.defaultExplicitEquivalent, true);
  assert.deepEqual(result.edges.defaultExplicitCalls, { document: 0, query: 1 });
  assert.equal(result.edges.defaultLambdaOneDifferent, true);
  assert.deepEqual(result.edges.defaultLambdaOneCalls, { document: 0, query: 1 });
  assert.deepEqual(result.edges.default.calls, { document: 0, query: 1 });
  assert.deepEqual(result.edges.empty.ids, []);
  assert.deepEqual(result.edges.empty.calls, { document: 0, query: 1 });
  assert.equal(result.edges.invalidParameters.kCounts["0"], 0);
  assert.equal(result.edges.invalidParameters.kCounts["-1"], 0);
  assert.equal(result.edges.invalidParameters.kCounts["1.5"], 2);
  assert.equal(result.edges.invalidParameters.kCounts.NaN, 1);
  assert.equal(result.edges.invalidParameters.kCounts.Infinity, 8);
  assert.equal(result.edges.invalidParameters.fetchKCounts["-1"], 3);
  assert.equal(result.edges.invalidParameters.fetchKCounts["0"], 0);
  assert.equal(result.edges.invalidParameters.fetchKCounts.NaN, 0);
  assert.equal(result.edges.invalidParameters.fetchKCounts["1.5"], 1);
  assert.equal(result.edges.invalidParameters.fetchKCounts.Infinity, 3);
  assert.equal(result.edges.invalidParameters.outOfRangeLambdaCount, 3);
  for (const calls of [...Object.values(result.edges.invalidParameters.kCalls), ...Object.values(result.edges.invalidParameters.fetchKCalls), result.edges.invalidParameters.outOfRangeLambdaCalls]) {
    assert.deepEqual(calls, { document: 0, query: 1 });
  }
});

test("exact ties validate result membership without assuming order", async () => {
  const result = await runMmrExperiment();
  assert.equal(new Set(result.edges.ties.fullIds).size, 3);
  assert.deepEqual(new Set(result.edges.ties.fullIds), new Set(result.edges.ties.expectedIds));
  assert.deepEqual(result.edges.ties.fullCalls, { document: 0, query: 1 });
  assert.equal(result.edges.ties.topKIds.length, 2);
  assert.equal(new Set(result.edges.ties.topKIds).size, 2);
  assert.deepEqual(result.edges.ties.topKCalls, { document: 0, query: 1 });
  assert.ok(result.edges.ties.topKIds.every((id) => result.edges.ties.expectedIds.includes(id)));
});

test("query-provider failure propagates without application retry", async () => {
  const result = await runMmrExperiment();
  assert.equal(result.edges.failure.caughtSameError, true);
  assert.deepEqual(result.edges.failure.calls, { document: 0, query: 1 });
});
