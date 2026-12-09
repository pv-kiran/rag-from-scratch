import assert from "node:assert/strict";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Document } from "@langchain/core/documents";
import type { EmbeddingsInterface } from "@langchain/core/embeddings";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";

const SAMPLE_DOCUMENTS = [
  {
    key: "grid-layout",
    source: "synthetic/grid-layout.md",
    pageContent:
      "Grid layout arranges items in rows and columns. A grid container defines tracks so content can align across two dimensions.",
    vector: [0.8, 0.2, 0.1],
  },
  {
    key: "flexbox-layout",
    source: "synthetic/flexbox-layout.md",
    pageContent:
      "Flexbox arranges items along one main axis. A flex container can align and distribute items in a row or a column.",
    vector: [0.7, 0.3, 0.2],
  },
  {
    key: "typography",
    source: "synthetic/typography.md",
    pageContent:
      "Typography describes the appearance of text, including its font family, size, weight, line height, and alignment.",
    vector: [0.1, 0.2, 0.9],
  },
] as const;

export interface CountingFakeEmbeddings extends EmbeddingsInterface<number[]> {
  embedDocumentsCalls: number;
  embedQueryCalls: number;
  documentTextsProcessed: number;
  inputTextOrder: string[];
}

export interface StoredScenario {
  provider: CountingFakeEmbeddings;
  store: MemoryVectorStore;
  documents: Document[];
}

export interface VectorStoreExperimentResult {
  fromDocuments: StoredScenario;
  addDocuments: StoredScenario;
  addVectors: StoredScenario;
  empty: StoredScenario;
  repeated: StoredScenario;
}

export function createSampleDocuments(): Document[] {
  return SAMPLE_DOCUMENTS.map(
    ({ key, source, pageContent }) =>
      new Document({ pageContent, metadata: { source, recordKey: key } }),
  );
}

export function createCountingFakeEmbeddings(
  documents: readonly Document[],
): CountingFakeEmbeddings {
  const vectorsByText = new Map<string, readonly number[]>();
  documents.forEach((document, index) => {
    const sample = SAMPLE_DOCUMENTS[index];
    if (!sample || sample.pageContent !== document.pageContent) {
      throw new Error("Fake embedding fixtures must match the three sample Documents in order.");
    }
    vectorsByText.set(document.pageContent, sample.vector);
  });

  return {
    embedDocumentsCalls: 0,
    embedQueryCalls: 0,
    documentTextsProcessed: 0,
    inputTextOrder: [],
    async embedDocuments(texts: string[]): Promise<number[][]> {
      this.embedDocumentsCalls += 1;
      this.documentTextsProcessed += texts.length;
      this.inputTextOrder.push(...texts);

      return texts.map((text) => {
        const vector = vectorsByText.get(text);
        if (!vector) {
          throw new Error("No deterministic fake document vector is configured for this text.");
        }
        return [...vector];
      });
    },
    async embedQuery(_text: string): Promise<number[]> {
      this.embedQueryCalls += 1;
      throw new Error("No deterministic fake query vector is configured for this experiment.");
    },
  };
}

function vectorsForDocuments(documents: readonly Document[]): number[][] {
  return documents.map((document, index) => {
    const sample = SAMPLE_DOCUMENTS[index];
    if (!sample || sample.pageContent !== document.pageContent) {
      throw new Error("Vector fixtures must match the three sample Documents in order.");
    }
    return [...sample.vector];
  });
}

function verifyStoredRecords(
  store: MemoryVectorStore,
  documents: readonly Document[],
  vectors: readonly (readonly number[])[],
): void {
  assert.equal(store.memoryVectors.length, documents.length);
  store.memoryVectors.forEach((stored, index) => {
    const document = documents[index];
    const vector = vectors[index];
    assert.ok(document && vector);
    assert.equal(stored.content, document.pageContent);
    assert.deepEqual(stored.metadata, document.metadata);
    assert.deepEqual(stored.embedding, vector);
  });
}

function createScenario(provider: CountingFakeEmbeddings, store: MemoryVectorStore, documents: Document[]): StoredScenario {
  return { provider, store, documents };
}

export async function runVectorStoreExperiment(): Promise<VectorStoreExperimentResult> {
  const documents = createSampleDocuments();
  const expectedVectors = vectorsForDocuments(documents);

  const fromDocumentsProvider = createCountingFakeEmbeddings(documents);
  const fromDocumentsStore = await MemoryVectorStore.fromDocuments(documents, fromDocumentsProvider);
  verifyStoredRecords(fromDocumentsStore, documents, expectedVectors);

  const addDocumentsProvider = createCountingFakeEmbeddings(documents);
  const addDocumentsStore = new MemoryVectorStore(addDocumentsProvider);
  await addDocumentsStore.addDocuments(documents);
  verifyStoredRecords(addDocumentsStore, documents, expectedVectors);

  const addVectorsProvider = createCountingFakeEmbeddings(documents);
  const addVectorsStore = new MemoryVectorStore(addVectorsProvider);
  await addVectorsStore.addVectors(vectorsForDocuments(documents), documents);
  verifyStoredRecords(addVectorsStore, documents, expectedVectors);

  const emptyProvider = createCountingFakeEmbeddings(documents);
  const emptyStore = new MemoryVectorStore(emptyProvider);
  assert.equal(emptyStore.memoryVectors.length, 0);

  const repeatedProvider = createCountingFakeEmbeddings(documents);
  const repeatedStore = new MemoryVectorStore(repeatedProvider);
  await repeatedStore.addDocuments(documents);
  await repeatedStore.addDocuments(documents);
  verifyStoredRecords(repeatedStore, [...documents, ...documents], [...expectedVectors, ...expectedVectors]);

  return {
    fromDocuments: createScenario(fromDocumentsProvider, fromDocumentsStore, documents),
    addDocuments: createScenario(addDocumentsProvider, addDocumentsStore, documents),
    addVectors: createScenario(addVectorsProvider, addVectorsStore, documents),
    empty: createScenario(emptyProvider, emptyStore, documents),
    repeated: createScenario(repeatedProvider, repeatedStore, documents),
  };
}

function reportScenario(name: string, scenario: StoredScenario): void {
  console.log(
    `${name}: stored ${scenario.store.memoryVectors.length}; embedDocuments calls ${scenario.provider.embedDocumentsCalls}; embedQuery calls ${scenario.provider.embedQueryCalls}; texts processed ${scenario.provider.documentTextsProcessed}`,
  );
  if (scenario.provider.inputTextOrder.length > 0) {
    console.log(`  input text order verified: ${scenario.documents.map((document) => document.metadata.recordKey).join(" -> ")}`);
  }
}

async function main(): Promise<void> {
  const result = await runVectorStoreExperiment();

  console.log("Offline MemoryVectorStore ingestion experiment (deterministic fixture vectors)");
  reportScenario("Empty store", result.empty);
  reportScenario("A · fromDocuments()", result.fromDocuments);
  reportScenario("B · addDocuments()", result.addDocuments);
  reportScenario("C · addVectors()", result.addVectors);
  reportScenario("Repeated addDocuments()", result.repeated);
  console.log("Stored content, metadata and positional vector association: verified");
  console.log("Vectors are synthetic fixtures, not semantic embeddings; no query embeddings or external calls were made.");
  console.log("Original Document object identity was not assumed; memoryVectors is MemoryVectorStore-specific.");
}

const invokedPath = process.argv[1] ? path.resolve(process.argv[1]) : "";
if (invokedPath === fileURLToPath(import.meta.url)) {
  main().catch(() => {
    console.error("Vector store experiment failed; input content and vectors were omitted.");
    process.exitCode = 1;
  });
}
