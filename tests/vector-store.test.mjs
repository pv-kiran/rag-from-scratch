import assert from "node:assert/strict";
import test from "node:test";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import {
  createCountingFakeEmbeddings,
  createSampleDocuments,
  runVectorStoreExperiment,
} from "../dist/experiments/vector-store-experiment.js";

const expectedVectors = [
  [0.8, 0.2, 0.1],
  [0.7, 0.3, 0.2],
  [0.1, 0.2, 0.9],
];

function assertStoredValues(store, documents, vectors) {
  assert.equal(store.memoryVectors.length, documents.length);
  store.memoryVectors.forEach((stored, index) => {
    assert.equal(stored.content, documents[index].pageContent);
    assert.deepEqual(stored.metadata, documents[index].metadata);
    assert.deepEqual(stored.embedding, vectors[index]);
  });
}

test("counting fake embeddings are deterministic, ordered, fresh, and reject unknown inputs", async () => {
  const documents = createSampleDocuments();
  const provider = createCountingFakeEmbeddings(documents);
  const first = await provider.embedDocuments(documents.slice(0, 2).map((document) => document.pageContent));
  const second = await provider.embedDocuments([documents[0].pageContent]);

  assert.deepEqual(first, expectedVectors.slice(0, 2));
  assert.deepEqual(second, [expectedVectors[0]]);
  assert.notStrictEqual(first[0], second[0]);
  assert.notStrictEqual(first[0], expectedVectors[0]);
  assert.deepEqual(provider.inputTextOrder, documents.slice(0, 2).map((document) => document.pageContent).concat(documents[0].pageContent));
  assert.equal(provider.embedDocumentsCalls, 2);
  assert.equal(provider.documentTextsProcessed, 3);
  await assert.rejects(provider.embedDocuments(["unknown fixture text"]), /No deterministic fake document vector/);
  await assert.rejects(provider.embedQuery("unsupported query"), /No deterministic fake query vector/);
  assert.equal(provider.embedQueryCalls, 1);
});

test("fromDocuments embeds texts once and preserves stored content, metadata, and vector order", async () => {
  const documents = createSampleDocuments();
  const provider = createCountingFakeEmbeddings(documents);
  const store = await MemoryVectorStore.fromDocuments(documents, provider);

  assert.equal(provider.embedDocumentsCalls, 1);
  assert.equal(provider.embedQueryCalls, 0);
  assert.equal(provider.documentTextsProcessed, 3);
  assert.deepEqual(provider.inputTextOrder, documents.map((document) => document.pageContent));
  assertStoredValues(store, documents, expectedVectors);
});

test("addDocuments embeds texts once and preserves stored content, metadata, and vector order", async () => {
  const documents = createSampleDocuments();
  const provider = createCountingFakeEmbeddings(documents);
  const store = new MemoryVectorStore(provider);

  await store.addDocuments(documents);

  assert.equal(provider.embedDocumentsCalls, 1);
  assert.equal(provider.embedQueryCalls, 0);
  assert.equal(provider.documentTextsProcessed, 3);
  assert.deepEqual(provider.inputTextOrder, documents.map((document) => document.pageContent));
  assertStoredValues(store, documents, expectedVectors);
});

test("addVectors stores positional vector-document pairs without embedding calls", async () => {
  const documents = createSampleDocuments();
  const provider = createCountingFakeEmbeddings(documents);
  const store = new MemoryVectorStore(provider);
  const suppliedVectors = expectedVectors.map((vector) => [...vector]);

  await store.addVectors(suppliedVectors, documents);

  assert.equal(provider.embedDocumentsCalls, 0);
  assert.equal(provider.embedQueryCalls, 0);
  assert.equal(provider.documentTextsProcessed, 0);
  assert.deepEqual(provider.inputTextOrder, []);
  assertStoredValues(store, documents, expectedVectors);
});

test("empty stores start with no records, while repeated insertion appends duplicates", async () => {
  const documents = createSampleDocuments();
  const provider = createCountingFakeEmbeddings(documents);
  const emptyStore = new MemoryVectorStore(provider);
  assert.equal(emptyStore.memoryVectors.length, 0);
  assert.equal(provider.embedDocumentsCalls, 0);

  const repeatedStore = new MemoryVectorStore(provider);
  await repeatedStore.addDocuments(documents);
  await repeatedStore.addDocuments(documents);

  assert.equal(repeatedStore.memoryVectors.length, 6);
  assert.equal(provider.embedDocumentsCalls, 2);
  assert.equal(provider.documentTextsProcessed, 6);
  assert.deepEqual(provider.inputTextOrder, [...documents, ...documents].map((document) => document.pageContent));
  assertStoredValues(repeatedStore, [...documents, ...documents], [...expectedVectors, ...expectedVectors]);
});

test("the complete offline experiment keeps stores and provider counters independent", async () => {
  const result = await runVectorStoreExperiment();

  assert.deepEqual(
    [
      result.fromDocuments.provider.embedDocumentsCalls,
      result.addDocuments.provider.embedDocumentsCalls,
      result.addVectors.provider.embedDocumentsCalls,
    ],
    [1, 1, 0],
  );
  assert.deepEqual(
    [result.fromDocuments.store.memoryVectors.length, result.addDocuments.store.memoryVectors.length, result.addVectors.store.memoryVectors.length],
    [3, 3, 3],
  );
  assert.equal(result.empty.store.memoryVectors.length, 0);
  assert.equal(result.repeated.store.memoryVectors.length, 6);
  assert.notStrictEqual(result.fromDocuments.store, result.addDocuments.store);
  assert.notStrictEqual(result.fromDocuments.provider, result.addDocuments.provider);
});
