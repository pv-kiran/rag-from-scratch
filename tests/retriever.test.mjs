import assert from "node:assert/strict";
import test from "node:test";
import { Document } from "@langchain/core/documents";
import { runRetrieverExperiment, runRetrieverFailureExperiment, RETRIEVER_QUESTION } from "../dist/experiments/retriever-experiment.js";
import { createSearchDocuments } from "../dist/experiments/vector-search-experiment.js";

const ids = (documents) => documents.map((doc) => doc.metadata.recordKey);

test("retriever creation is inert and invocation matches direct search without score output", async () => {
  const result = await runRetrieverExperiment();
  assert.deepEqual(result.creationCalls, { documents: 0, queries: 0 });
  assert.deepEqual(ids(result.retrieved), ["grid-layout", "flexbox-layout", "typography"]);
  assert.deepEqual(ids(result.direct), ids(result.retrieved));
  assert.deepEqual(result.retrieved.map(({ pageContent, metadata }) => ({ pageContent, metadata })), result.direct.map(({ pageContent, metadata }) => ({ pageContent, metadata })));
  assert.ok(result.retrieved.every((doc) => typeof doc.pageContent === "string"));
  assert.ok(result.retrieved.every((doc) => doc instanceof Document));
  assert.equal("score" in result.retrieved[0], false);
  assert.deepEqual(result.scored.map(([doc]) => doc.metadata.recordKey), ids(result.retrieved));
  const reference = [0.999578610238, 0.972329088305, 0.255813953488];
  result.scored.forEach(([, score], index) => assert.ok(Math.abs(score - reference[index]) <= 1e-12));
  assert.deepEqual(result.directCalls, { documents: 0, queries: 1 });
  assert.deepEqual(result.scoredCalls, { documents: 0, queries: 1 });
  assert.equal(result.cumulativeCalls.documents, 0);
});

test("Top-K and installed default K are explicit and capped by stored record count", async () => {
  const result = await runRetrieverExperiment();
  assert.equal(result.defaultK, 4);
  assert.deepEqual(Object.fromEntries(Object.entries(result.topK).map(([k, values]) => [k, values.length])), { "1": 1, "2": 2, "3": 3, "5": 3 });
  assert.equal(result.defaultIds.length, 3);
  assert.ok(result.invocationCalls.every((calls) => calls.queries === 1 && calls.documents === 0));
});

test("metadata filters include only eligible records before Top-K selection and preserve content", async () => {
  const result = await runRetrieverExperiment();
  assert.deepEqual(result.filters.layout, ["grid-layout", "flexbox-layout"]);
  assert.deepEqual(result.filters.typography, ["typography"]);
  assert.deepEqual(result.filters.typographyK1, ["typography"]);
  assert.deepEqual(result.filters.typographyK1Calls, { documents: 0, queries: 1 });
  assert.notEqual(result.retrieved[0].metadata.recordKey, result.filters.typographyK1[0]);
  for (const [id, documents] of [["grid-layout", result.filters.layoutDocuments], ["flexbox-layout", result.filters.layoutDocuments], ["typography", result.filters.typographyDocuments], ["typography", result.filters.typographyK1Documents]]) {
    const original = createSearchDocuments().find((item) => item.metadata.recordKey === id);
    const actual = documents.find((item) => item.metadata.recordKey === id);
    assert.ok(actual);
    assert.equal(actual.pageContent, original.pageContent);
    assert.deepEqual(actual.metadata, original.metadata);
  }
});

test("repeated and multiple retrievers reuse one store without document embedding or duplicate insertion", async () => {
  const result = await runRetrieverExperiment();
  assert.deepEqual(result.repeated.first, result.repeated.second);
  assert.deepEqual(result.repeated.secondRetriever, result.repeated.first);
  assert.deepEqual(result.repeated.calls, { documents: 0, queries: 2 });
  assert.deepEqual(result.repeated.secondRetrieverCalls, { documents: 0, queries: 1 });
  assert.equal(result.repeated.storedCount, 3);
  assert.equal(result.cumulativeCalls.documents, 0);
});

test("empty and unrelated retrieval retain nearest-neighbor semantics", async () => {
  const result = await runRetrieverExperiment();
  assert.deepEqual(result.empty.creationCalls, { documents: 0, queries: 0 });
  assert.deepEqual(result.empty.ids, []);
  assert.deepEqual(result.empty.invocationCalls, { documents: 0, queries: 1 });
  assert.deepEqual(result.unrelated.ids, ["typography", "grid-layout", "flexbox-layout"]);
  assert.deepEqual(result.unrelated.calls, { documents: 0, queries: 1 });
});

test("query provider error rejects retriever invocation unchanged and is not retried", async () => {
  const result = await runRetrieverFailureExperiment();
  assert.equal(result.caught, result.expected);
  assert.deepEqual(result.calls, { documents: 0, queries: 1 });
});

test("natural-language fixture mapping is deterministic", async () => {
  const result = await runRetrieverExperiment();
  assert.equal(result.provider.queryInputs.includes(RETRIEVER_QUESTION), true);
  assert.equal(result.provider.queryInputs.includes("What is the capital of Japan?"), true);
  assert.ok(result.provider.queryInputs.every((input) => input === RETRIEVER_QUESTION || input === "What is the capital of Japan?"));
});
