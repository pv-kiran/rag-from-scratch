import assert from "node:assert/strict";
import test from "node:test";
import { Document } from "@langchain/core/documents";
import { VectorStoreRetriever } from "@langchain/core/vectorstores";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { createMmrScenario, MMR_QUESTION } from "../dist/experiments/mmr-experiment.js";
import { createRetriever, RetrieverConfigurationError } from "../dist/retrieval-service.js";

async function createSpiedScenario() {
  const scenario = await createMmrScenario();
  const original = scenario.store.asRetriever.bind(scenario.store);
  scenario.store.asRetrieverCalls = 0;
  scenario.store.asRetriever = (...args) => {
    scenario.store.asRetrieverCalls += 1;
    return original(...args);
  };
  return scenario;
}

test("omitted and empty configuration resolve to application similarity defaults", async () => {
  const { store, provider } = await createSpiedScenario();
  for (const retriever of [createRetriever(store), createRetriever(store, {})]) {
    assert.ok(retriever instanceof VectorStoreRetriever);
    assert.equal(retriever.searchType, "similarity");
    assert.equal(retriever.k, 4);
    assert.equal(retriever.filter, undefined);
    assert.equal(typeof retriever.invoke, "function");
    assert.equal(typeof retriever.pipe, "function");
  }
  assert.equal(store.asRetrieverCalls, 2);
  assert.deepEqual([provider.embedDocumentsCalls, provider.embedQueryCalls], [0, 0]);
});

test("partial MMR configuration resolves fetchK and lambda defaults without mutating input", async () => {
  const { store } = await createSpiedScenario();
  const config = { searchType: "mmr", k: 3 };
  const original = { ...config };
  const retriever = createRetriever(store, config);
  assert.deepEqual(config, original);
  assert.equal(retriever.searchType, "mmr");
  assert.equal(retriever.k, 3);
  assert.deepEqual(retriever.searchKwargs, { fetchK: 20, lambda: 0.5 });
});

test("undefined optional settings default and omitted fetchK expands to K above twenty", async () => {
  const { store } = await createSpiedScenario();
  const similarity = createRetriever(store, { searchType: undefined, k: undefined, fetchK: undefined, lambda: undefined });
  assert.equal(similarity.searchType, "similarity");
  assert.equal(similarity.k, 4);
  const mmr = createRetriever(store, { searchType: "mmr", k: 25, fetchK: undefined, lambda: undefined });
  assert.equal(mmr.k, 25);
  assert.deepEqual(mmr.searchKwargs, { fetchK: 25, lambda: 0.5 });
  const defaultK = createRetriever(store, { searchType: "mmr", fetchK: undefined });
  assert.equal(defaultK.k, 4);
  assert.deepEqual(defaultK.searchKwargs, { fetchK: 20, lambda: 0.5 });
});

test("valid similarity and MMR options preserve MemoryVectorStore filter behavior", async () => {
  const { store, provider } = await createSpiedScenario();
  const filter = (document) => document.metadata.category === "typography-unrelated";
  const similarity = createRetriever(store, { searchType: "similarity", k: 2, filter });
  const mmr = createRetriever(store, { searchType: "mmr", k: 2, fetchK: 8, lambda: 1, filter });
  assert.equal(similarity.filter, filter);
  assert.equal(mmr.filter, filter);
  assert.deepEqual(mmr.searchKwargs, { fetchK: 8, lambda: 1 });
  assert.deepEqual((await similarity.invoke(MMR_QUESTION)).map((doc) => doc.metadata.recordKey), ["font-weight-utilities"]);
  assert.deepEqual((await mmr.invoke(MMR_QUESTION)).map((doc) => doc.metadata.recordKey), ["font-weight-utilities"]);
  assert.equal(provider.embedQueryCalls, 2);
  assert.equal(provider.embedDocumentsCalls, 0);
});

test("lambda boundary values are accepted and forwarded", async () => {
  const { store } = await createSpiedScenario();
  for (const lambda of [0, 1]) {
    const retriever = createRetriever(store, { searchType: "mmr", k: 1, lambda });
    assert.equal(retriever.searchKwargs.lambda, lambda);
    assert.equal((await retriever.invoke(MMR_QUESTION)).length, 1);
  }
});

test("invalid runtime configurations fail before asRetriever or embedding calls", async () => {
  const invalid = [
    null,
    [],
    "similarity",
    new Date(),
    Object.create({ k: 3 }),
    { searchType: "distance" },
    ...[0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, Number.MAX_SAFE_INTEGER + 1, "3", null].map((k) => ({ k })),
    ...[0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY, Number.MAX_SAFE_INTEGER + 1, "20", null].map((fetchK) => ({ searchType: "mmr", fetchK })),
    { searchType: "mmr", k: 5, fetchK: 4 },
    ...[-0.01, 1.01, Number.NaN, Number.POSITIVE_INFINITY, "0.5", null].map((lambda) => ({ searchType: "mmr", lambda })),
    { filter: "category === layout" },
    { filter: null },
    { unknown: true },
    { searchType: "similarity", fetchK: 3 },
    { searchType: "similarity", lambda: 0.5 },
    { [Symbol("unexpected")]: true },
  ];
  const { store, provider } = await createSpiedScenario();
  for (const config of invalid) {
    assert.throws(() => createRetriever(store, config), RetrieverConfigurationError);
  }
  assert.equal(store.asRetrieverCalls, 0);
  assert.deepEqual([provider.embedDocumentsCalls, provider.embedQueryCalls], [0, 0]);
});

test("undefined MMR-only values are omitted in similarity configuration", async () => {
  const { store } = await createSpiedScenario();
  const retriever = createRetriever(store, { searchType: "similarity", fetchK: undefined, lambda: undefined });
  assert.equal(retriever.searchType, "similarity");
  assert.equal(retriever.searchKwargs, undefined);
});

test("native retrievers share one vector store, preserve Documents, and embed once per invoke", async () => {
  const { store, provider, documents } = await createSpiedScenario();
  const similarity = createRetriever(store, { k: 3 });
  const mmr = createRetriever(store, { searchType: "mmr", k: 3, fetchK: 8, lambda: 0.5 });
  assert.equal(similarity.vectorStore, store);
  assert.equal(mmr.vectorStore, store);
  assert.deepEqual([provider.embedDocumentsCalls, provider.embedQueryCalls], [0, 0]);
  const found = await similarity.invoke(MMR_QUESTION);
  assert.deepEqual(found.map((doc) => doc.metadata.recordKey), ["grid-template-columns", "equal-width-grid-columns", "grid-columns-example"]);
  assert.equal(found[0].pageContent, documents[0].pageContent);
  assert.deepEqual(found[0].metadata, documents[0].metadata);
  assert.equal(provider.embedQueryCalls, 1);
  const composed = similarity.pipe((items) => items.map((item) => item.metadata.recordKey));
  assert.deepEqual(await composed.invoke(MMR_QUESTION), ["grid-template-columns", "equal-width-grid-columns", "grid-columns-example"]);
  assert.deepEqual([provider.embedDocumentsCalls, provider.embedQueryCalls], [0, 2]);
  assert.equal(store.memoryVectors.length, 8);
});

test("empty-store retrieval still embeds the query once", async () => {
  const { store, provider } = await createMmrScenario([]);
  const retriever = createRetriever(store, { searchType: "mmr", k: 3, fetchK: 12, lambda: 0.5 });
  assert.deepEqual(await retriever.invoke(MMR_QUESTION), []);
  assert.deepEqual([provider.embedDocumentsCalls, provider.embedQueryCalls], [0, 1]);
});

test("native retriever passes empty and whitespace query strings to the provider unchanged", async () => {
  const queryInputs = [];
  const embeddings = {
    async embedDocuments() { throw new Error("query provider document embedding is not expected"); },
    async embedQuery(query) { queryInputs.push(query); return [1, 0, 0, 0]; },
  };
  const store = new MemoryVectorStore(embeddings);
  await store.addVectors([[1, 0, 0, 0]], [new Document({ pageContent: "fixture", metadata: { source: "fixture.md" } })]);
  const retriever = createRetriever(store);
  assert.equal((await retriever.invoke("")).length, 1);
  assert.equal((await retriever.invoke("   ")).length, 1);
  assert.deepEqual(queryInputs, ["", "   "]);
});

test("query-provider errors propagate unchanged without application retries", async () => {
  const { store, provider } = await createMmrScenario();
  const expected = new Error("synthetic query embedding failure");
  provider.embedQuery = async () => {
    provider.embedQueryCalls += 1;
    throw expected;
  };
  const retriever = createRetriever(store, { searchType: "mmr" });
  await assert.rejects(retriever.invoke(MMR_QUESTION), (error) => error === expected);
  assert.equal(provider.embedQueryCalls, 1);
  assert.equal(provider.embedDocumentsCalls, 0);
});
