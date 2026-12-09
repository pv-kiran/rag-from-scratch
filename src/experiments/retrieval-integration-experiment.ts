import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { Document } from "@langchain/core/documents";
import type { EmbeddingsInterface } from "@langchain/core/embeddings";
import { VectorStoreRetriever } from "@langchain/core/vectorstores";
import { initializeKnowledgeBase } from "../knowledge-base.js";
import { createRetriever } from "../retrieval-service.js";

export const RETRIEVAL_INTEGRATION_QUESTIONS = {
  layout: "How do I create a responsive grid layout with appropriate spacing?",
  typography: "How can I adapt text size for a small screen?",
} as const;

const QUERY_VECTORS: Readonly<Record<string, readonly number[]>> = {
  [RETRIEVAL_INTEGRATION_QUESTIONS.layout]: [1, 0, 0, 0],
  [RETRIEVAL_INTEGRATION_QUESTIONS.typography]: [0, 0, 0, 1],
};

export interface ApprovedChunkVector {
  source: string;
  heading: string;
  chunkIndex: number;
  partIndex: number;
  sha256: string;
  vector: readonly number[];
}

/** SHA-256 values pin exact heading-chunk text from the original synthetic fixtures. */
export const APPROVED_CHUNK_VECTORS: readonly ApprovedChunkVector[] = [
  { source: "flex-layout.md", heading: "Creating a flex row", chunkIndex: 0, partIndex: 0, sha256: "8bcab1a7dcb472f7d0a72cfc44b528d8da6480cb848574e1b31f04ac4e57971a", vector: [0.83, 0.10, 0.54, 0] },
  { source: "flex-layout.md", heading: "Distributing available space", chunkIndex: 1, partIndex: 0, sha256: "0161cd3c3981a5fe6ed77f358581d279ff778f99e2dda5f4031949482057f3b9", vector: [0.79, 0, 0.20, 0.58] },
  { source: "flex-layout.md", heading: "Allowing items to wrap", chunkIndex: 2, partIndex: 0, sha256: "866ce7dc09d94412151eac3512eea5accbbdae34434aeaf334381fb42bf2974c", vector: [0.81, 0.05, 0.58, 0.05] },
  { source: "grid-layout.md", heading: "Defining a grid container", chunkIndex: 0, partIndex: 0, sha256: "35a73e07fca64a355525226967b13663f15ff35668fb18b2c9abb426963ee848", vector: [0.98, 0.20, 0, 0] },
  { source: "grid-layout.md", heading: "Choosing track sizes", chunkIndex: 1, partIndex: 0, sha256: "630759594f9e935ab58aa4b8366493b9184ba44bcc8e89e8c9094f300b826db7", vector: [0.97, 0.24, 0, 0] },
  { source: "grid-layout.md", heading: "Placing items across tracks", chunkIndex: 2, partIndex: 0, sha256: "b02a095e863b44425dc20b7be66ac53f470d83e130e59fa306fc558f75d99d95", vector: [0.95, 0.31, 0.01, 0] },
  { source: "responsive-layout.md", heading: "Starting with a narrow viewport", chunkIndex: 0, partIndex: 0, sha256: "6b1e2fcb1f30c7826bee8715b89d8b1d7e03a1b579cb29ee8e66afce6fc762ef", vector: [0.86, 0, 0.51, 0] },
  { source: "responsive-layout.md", heading: "Choosing breakpoint conditions", chunkIndex: 1, partIndex: 0, sha256: "a4fb6c5e6e98b3361e1827cb55f5ec6811fb6e90e34a332c6b0a81d5ff03f34c", vector: [0.84, 0, 0.52, 0.04] },
  { source: "responsive-layout.md", heading: "Adapting columns at larger widths", chunkIndex: 2, partIndex: 0, sha256: "909da3f8d01dbb9f8ef2bafe4aadb4822bdf2392addf4211999e3a416970186a", vector: [0.78, 0, 0.16, 0.62] },
  { source: "typography.md", heading: "Establishing a type scale", chunkIndex: 0, partIndex: 0, sha256: "5e9f97c2a1610cbd64a4919d1f2948340506dd5bea34082c9f4b54a49c5293f1", vector: [0.25, 0, 0, 0.97] },
  { source: "typography.md", heading: "Setting readable line length", chunkIndex: 1, partIndex: 0, sha256: "1ab902c135aeab92bf1aa2410845db570fb76014132eb7d88e31ea0e9323ab1b", vector: [0.20, 0.10, 0, 0.96] },
  { source: "typography.md", heading: "Adjusting text for small screens", chunkIndex: 2, partIndex: 0, sha256: "3ffdf7bb606e6e91d1679f02921080fe6c6587df4ac555cb6bf1dcd59cfb1c10", vector: [0.35, 0.10, 0.70, 0.15] },
];

export interface IntegrationDocumentProvider {
  calls: number;
  successfulCalls: number;
  batchSizes: number[];
  submittedDocuments: number;
  embedDocuments(texts: string[]): Promise<number[][]>;
}

export interface IntegrationQueryProvider extends EmbeddingsInterface<number[]> {
  queryCalls: number;
  successfulCalls: number;
  documentEmbeddingCalls: number;
  queryInputs: string[];
}

export function createRetrievalIntegrationProviders(): {
  documentProvider: IntegrationDocumentProvider;
  queryProvider: IntegrationQueryProvider;
} {
  const byHash = new Map<string, readonly number[]>();
  for (const spec of APPROVED_CHUNK_VECTORS) {
    if (byHash.has(spec.sha256)) throw new Error("Approved chunk mapping contains an ambiguous hash.");
    byHash.set(spec.sha256, spec.vector);
  }
  if (byHash.size !== 12) throw new Error("Approved chunk mapping must contain exactly twelve unique chunks.");

  const documentProvider: IntegrationDocumentProvider = {
    calls: 0,
    successfulCalls: 0,
    batchSizes: [],
    submittedDocuments: 0,
    async embedDocuments(texts) {
      this.calls += 1;
      this.batchSizes.push(texts.length);
      this.submittedDocuments += texts.length;
      const vectors = texts.map((text) => {
        const hash = createHash("sha256").update(text, "utf8").digest("hex");
        const vector = byHash.get(hash);
        if (!vector) throw new Error("Document input did not match an approved synthetic chunk.");
        return [...vector];
      });
      this.successfulCalls += 1;
      return vectors;
    },
  };

  const queryProvider: IntegrationQueryProvider = {
    queryCalls: 0,
    successfulCalls: 0,
    documentEmbeddingCalls: 0,
    queryInputs: [],
    async embedDocuments() {
      this.documentEmbeddingCalls += 1;
      throw new Error("Query provider must not embed documents.");
    },
    async embedQuery(text) {
      this.queryCalls += 1;
      this.queryInputs.push(text);
      const vector = QUERY_VECTORS[text];
      if (!vector) throw new Error("Query input did not match an approved synthetic question.");
      this.successfulCalls += 1;
      return [...vector];
    },
  };
  return { documentProvider, queryProvider };
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((item: unknown) => typeof item === "string");
}

function readStableMetadata(metadata: Record<string, unknown>) {
  const source = metadata.source;
  const headingPath = metadata.headingPath;
  const chunkIndex = metadata.chunkIndex;
  const partIndex = metadata.partIndex;
  if (typeof source !== "string" || !isStringArray(headingPath)
    || typeof chunkIndex !== "number" || typeof partIndex !== "number") {
    throw new Error("Chunk metadata is missing stable source and split identifiers.");
  }
  return { source, headingPath, chunkIndex, partIndex };
}

export function stableChunkIdentifier(metadata: Record<string, unknown>): string {
  const { source, headingPath, chunkIndex, partIndex } = readStableMetadata(metadata);
  return `${source}#${headingPath.join("/")}:${chunkIndex}:${partIndex}`;
}

function metadataSnapshot(metadata: Record<string, unknown>): Record<string, unknown> {
  return structuredClone(metadata);
}

function snapshotMemoryVectors(store: Awaited<ReturnType<typeof initializeKnowledgeBase>>["store"]) {
  return store.memoryVectors.map((record) => ({
    id: record.id ?? null,
    content: record.content,
    metadata: metadataSnapshot(record.metadata),
    embedding: [...record.embedding],
  }));
}

function resultSummary(documents: readonly Document[]) {
  return documents.map((document) => {
    const { source, headingPath, chunkIndex, partIndex } = readStableMetadata(document.metadata);
    return {
      id: stableChunkIdentifier(document.metadata),
      source,
      headingPath: [...headingPath],
      chunkIndex,
      partIndex,
    };
  });
}

function verifyStoredAssociation(store: Awaited<ReturnType<typeof initializeKnowledgeBase>>["store"]): number {
  const expectedByHash = new Map(APPROVED_CHUNK_VECTORS.map((spec) => [spec.sha256, spec]));
  const identifiers = new Set<string>();
  if (store.memoryVectors.length !== 12) throw new Error(`Expected 12 stored records, received ${store.memoryVectors.length}.`);
  for (const record of store.memoryVectors) {
    const spec = expectedByHash.get(createHash("sha256").update(record.content, "utf8").digest("hex"));
    if (!spec) throw new Error("Stored record content did not match an approved synthetic chunk.");
    const identifier = stableChunkIdentifier(record.metadata);
    if (identifiers.has(identifier)) throw new Error("Stored records contain a duplicate stable identifier.");
    identifiers.add(identifier);
    assert.equal(record.metadata.source, spec.source);
    assert.deepEqual(record.metadata.headingPath, [spec.heading]);
    assert.equal(record.metadata.chunkIndex, spec.chunkIndex);
    assert.equal(record.metadata.partIndex, spec.partIndex);
    assert.deepEqual(record.embedding, spec.vector);
  }
  return identifiers.size;
}

function countSnapshot(documentProvider: IntegrationDocumentProvider, queryProvider: IntegrationQueryProvider) {
  return {
    document: { calls: documentProvider.calls, successfulCalls: documentProvider.successfulCalls, submittedDocuments: documentProvider.submittedDocuments },
    query: { calls: queryProvider.queryCalls, successfulCalls: queryProvider.successfulCalls, documentEmbeddingCalls: queryProvider.documentEmbeddingCalls },
  };
}

async function captureRetrieval<T>(
  documentProvider: IntegrationDocumentProvider,
  queryProvider: IntegrationQueryProvider,
  operation: () => Promise<T>,
) {
  const before = countSnapshot(documentProvider, queryProvider);
  const result = await operation();
  const after = countSnapshot(documentProvider, queryProvider);
  return {
    result,
    calls: {
      document: after.document.calls - before.document.calls,
      query: after.query.calls - before.query.calls,
    },
  };
}

const FIXTURE_DIRECTORY = fileURLToPath(new URL("../../tests/fixtures/synthetic-layout-docs/", import.meta.url));

export async function runRetrievalIntegrationExperiment() {
  const { documentProvider, queryProvider } = createRetrievalIntegrationProviders();
  const beforeInitialization = countSnapshot(documentProvider, queryProvider);
  const initialized = await initializeKnowledgeBase(FIXTURE_DIRECTORY, {
    documentEmbeddingProvider: documentProvider,
    queryEmbeddingProvider: queryProvider,
    expectedDimensions: 4,
  });
  const stats = initialized.stats;
  assert.deepEqual(stats, {
    loadedFileCount: 4,
    sourceDocumentCount: 4,
    headingSectionCount: 12,
    finalChunkCount: 12,
    embeddedDocumentCount: 12,
    submittedVectorCount: 12,
  });
  assert.deepEqual(documentProvider.batchSizes, [12], "Default document embedding batch size should hold all twelve chunks.");
  assert.equal(documentProvider.calls, 1);
  assert.equal(documentProvider.successfulCalls, 1);
  assert.equal(documentProvider.submittedDocuments, 12);
  assert.equal(queryProvider.queryCalls, 0, "Initialization must not embed queries.");
  const initializationCalls = {
    document: documentProvider.calls - beforeInitialization.document.calls,
    query: queryProvider.queryCalls - beforeInitialization.query.calls,
  };

  const independentlyVerifiedStoredRecords = verifyStoredAssociation(initialized.store);
  const storedBefore = snapshotMemoryVectors(initialized.store);
  const beforeCreation = countSnapshot(documentProvider, queryProvider);
  const similarityRetriever = createRetriever(initialized.store, { searchType: "similarity", k: 3 });
  const mmrRetriever = createRetriever(initialized.store, {
    searchType: "mmr",
    k: 3,
    fetchK: 12,
    lambda: 0.5,
  });
  const retrieverCreationCalls = {
    document: documentProvider.calls - beforeCreation.document.calls,
    query: queryProvider.queryCalls - beforeCreation.query.calls,
  };
  const sameStore = similarityRetriever.vectorStore === mmrRetriever.vectorStore
    && similarityRetriever.vectorStore === initialized.store;

  const searches = [];
  for (const [name, question] of Object.entries(RETRIEVAL_INTEGRATION_QUESTIONS)) {
    const similarity = await captureRetrieval(documentProvider, queryProvider, () => similarityRetriever.invoke(question));
    const mmr = await captureRetrieval(documentProvider, queryProvider, () => mmrRetriever.invoke(question));
    searches.push({
      name,
      question,
      expectedSimilarityIds: name === "layout"
        ? ["grid-layout.md#Defining a grid container:0:0", "grid-layout.md#Choosing track sizes:1:0", "grid-layout.md#Placing items across tracks:2:0"]
        : ["typography.md#Setting readable line length:1:0", "typography.md#Establishing a type scale:0:0", "responsive-layout.md#Adapting columns at larger widths:2:0"],
      expectedMmrIds: name === "layout"
        ? ["grid-layout.md#Defining a grid container:0:0", "responsive-layout.md#Starting with a narrow viewport:0:0", "responsive-layout.md#Adapting columns at larger widths:2:0"]
        : ["typography.md#Setting readable line length:1:0", "typography.md#Establishing a type scale:0:0", "typography.md#Adjusting text for small screens:2:0"],
      similarity: { results: resultSummary(similarity.result), calls: similarity.calls },
      mmr: { results: resultSummary(mmr.result), calls: mmr.calls },
    });
  }

  const storedAfter = snapshotMemoryVectors(initialized.store);
  assert.deepEqual(storedAfter, storedBefore, "Retrieval must not mutate stored vectors, content, metadata or IDs.");
  assert.equal(verifyStoredAssociation(initialized.store), independentlyVerifiedStoredRecords);
  assert.equal(documentProvider.calls, 1, "Retrieval must not re-embed documents.");
  assert.equal(queryProvider.queryCalls, 4, "Each of four retrieval invocations must embed one query.");
  assert.equal(queryProvider.successfulCalls, 4);
  assert.equal(queryProvider.documentEmbeddingCalls, 0);
  assert.deepEqual(searches.map(({ similarity, mmr }) => [similarity.calls, mmr.calls]), [
    [{ document: 0, query: 1 }, { document: 0, query: 1 }],
    [{ document: 0, query: 1 }, { document: 0, query: 1 }],
  ]);

  return {
    initialized,
    stats,
    initializationCalls,
    independentlyVerifiedStoredRecords,
    documentProvider,
    queryProvider,
    retrieverCreationCalls,
    retrieverConfigurations: {
      similarity: { searchType: similarityRetriever.searchType, k: similarityRetriever.k },
      mmr: { searchType: mmrRetriever.searchType, k: mmrRetriever.k, fetchK: mmrRetriever.searchKwargs?.fetchK, lambda: mmrRetriever.searchKwargs?.lambda },
    },
    searches,
    sameStore,
    storedSnapshotUnchanged: true,
    cumulativeCalls: countSnapshot(documentProvider, queryProvider),
  };
}

export async function runRunnableCompositionExperiment() {
  const { documentProvider, queryProvider } = createRetrievalIntegrationProviders();
  const initialized = await initializeKnowledgeBase(FIXTURE_DIRECTORY, {
    documentEmbeddingProvider: documentProvider,
    queryEmbeddingProvider: queryProvider,
    expectedDimensions: 4,
  });
  const retriever = createRetriever(initialized.store, { searchType: "similarity", k: 3 });
  const composed = retriever.pipe((documents) => documents.map((document) => document.metadata.source));
  const sources = await composed.invoke(RETRIEVAL_INTEGRATION_QUESTIONS.layout);
  assert.equal(documentProvider.calls, 1);
  assert.equal(queryProvider.queryCalls, 1);
  assert.equal(initialized.store.memoryVectors.length, 12);
  return {
    isNativeRetriever: retriever instanceof VectorStoreRetriever,
    composedResultSources: sources,
    documentCalls: documentProvider.calls,
    queryCalls: queryProvider.queryCalls,
    storedRecords: initialized.store.memoryVectors.length,
  };
}

async function main(): Promise<void> {
  const result = await runRetrievalIntegrationExperiment();
  const composition = await runRunnableCompositionExperiment();
  console.log("Offline knowledge base and native retriever integration (original synthetic fixtures)");
  console.log(`Ingestion files / source Documents / heading sections / final chunks: ${result.stats.loadedFileCount} / ${result.stats.sourceDocumentCount} / ${result.stats.headingSectionCount} / ${result.stats.finalChunkCount}`);
  console.log(`Validated embeddings / submitted vectors / independently verified stored records: ${result.stats.embeddedDocumentCount} / ${result.stats.submittedVectorCount} / ${result.independentlyVerifiedStoredRecords}`);
  console.log(`Initialization provider calls: document=${result.initializationCalls.document} batchSizes=${JSON.stringify(result.documentProvider.batchSizes)}; query=${result.initializationCalls.query}`);
  console.log(`Retriever configurations: ${JSON.stringify(result.retrieverConfigurations)}; same store=${result.sameStore}; creation calls=${JSON.stringify(result.retrieverCreationCalls)}`);
  for (const search of result.searches) {
    const matchesExpected = (actual: readonly { id: string }[], expected: readonly string[]) => actual.map((item) => item.id).join("|") === expected.join("|");
    console.log(`${search.name} question: ${search.question}`);
    console.log(`  similarity: ${search.similarity.results.map((item) => `${item.id} [${item.source} :: ${item.headingPath.join(" / ")}]`).join(" | ")}; expected order=${matchesExpected(search.similarity.results, search.expectedSimilarityIds)}; calls=${JSON.stringify(search.similarity.calls)}`);
    console.log(`  MMR: ${search.mmr.results.map((item) => `${item.id} [${item.source} :: ${item.headingPath.join(" / ")}]`).join(" | ")}; expected order=${matchesExpected(search.mmr.results, search.expectedMmrIds)}; calls=${JSON.stringify(search.mmr.calls)}`);
  }
  console.log(`Primary cumulative calls=${JSON.stringify(result.cumulativeCalls)}; stored snapshot unchanged=${result.storedSnapshotUnchanged}`);
  console.log(`Runnable composition: native retriever=${composition.isNativeRetriever}; sources=${JSON.stringify(composition.composedResultSources)}; calls=document ${composition.documentCalls}, query ${composition.queryCalls}; records=${composition.storedRecords}`);
  console.log("The experiment uses synthetic deterministic vectors; rankings do not establish semantic retrieval quality.");
}

const invokedPath = process.argv[1] ? path.resolve(process.argv[1]) : "";
if (invokedPath === fileURLToPath(import.meta.url)) main().catch(() => {
  console.error("Retrieval integration experiment failed; fixture content and vectors were omitted.");
  process.exitCode = 1;
});
