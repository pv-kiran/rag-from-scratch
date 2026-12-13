import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Document } from "@langchain/core/documents";
import type { EmbeddingsInterface } from "@langchain/core/embeddings";
import { RunnableLambda } from "@langchain/core/runnables";
import { ContextFormattingError, formatContext, type FormattedContext } from "../context-formatter.js";
import { initializeKnowledgeBase } from "../knowledge-base.js";
import { createRetriever } from "../retrieval-service.js";
import {
  APPROVED_CHUNK_VECTORS,
  RETRIEVAL_INTEGRATION_QUESTIONS,
  createRetrievalIntegrationProviders,
  stableChunkIdentifier,
} from "./retrieval-integration-experiment.js";

const FIXTURE_DIRECTORY = fileURLToPath(new URL("../../tests/fixtures/synthetic-layout-docs/", import.meta.url));
const QUESTION = RETRIEVAL_INTEGRATION_QUESTIONS.layout;

function snapshotDocument(document: Document) {
  return {
    pageContent: document.pageContent,
    id: document.id,
    metadata: structuredClone(document.metadata),
  };
}

function snapshotStore(store: Awaited<ReturnType<typeof initializeKnowledgeBase>>["store"]) {
  return store.memoryVectors.map((record) => ({
    id: record.id ?? null,
    content: record.content,
    metadata: structuredClone(record.metadata),
    embedding: [...record.embedding],
  }));
}

function verifyStoredRecords(store: Awaited<ReturnType<typeof initializeKnowledgeBase>>["store"]) {
  const specs = new Map(APPROVED_CHUNK_VECTORS.map((spec) => [spec.sha256, spec]));
  assert.equal(store.memoryVectors.length, 12);
  const keys = new Set<string>();
  for (const record of store.memoryVectors) {
    const digest = createHash("sha256").update(record.content, "utf8").digest("hex");
    const spec = specs.get(digest);
    assert.ok(spec, "Stored content must match an approved synthetic fixture chunk.");
    assert.deepEqual(record.embedding, spec.vector);
    assert.equal(record.metadata.source, spec.source);
    assert.deepEqual(record.metadata.headingPath, [spec.heading]);
    assert.equal(record.metadata.chunkIndex, spec.chunkIndex);
    assert.equal(record.metadata.partIndex, spec.partIndex);
    keys.add(stableChunkIdentifier(record.metadata));
  }
  assert.equal(keys.size, 12);
  return keys.size;
}

function formatterRunnable(maxContextChars?: number) {
  let invocations = 0;
  const runnable = RunnableLambda.from((documents: Document[]) => {
    invocations += 1;
    return formatContext(documents, maxContextChars === undefined ? undefined : { maxContextChars });
  });
  return { runnable, get invocations() { return invocations; } };
}

function outputSummary(output: FormattedContext) {
  return {
    contextChars: output.stats.contextChars,
    includedDocuments: output.stats.includedDocuments,
    excludedDocuments: output.stats.excludedDocuments,
    remainingContextChars: output.stats.remainingContextChars,
    sourceIds: output.sources.map((source) => source.id),
    stableIds: output.sources.map((source) => `${source.source}#${source.headingPath.join("/")}:${source.chunkIndex}:${source.partIndex}`),
  };
}

async function runFailureExperiments() {
  const { documentProvider, queryProvider } = createRetrievalIntegrationProviders();
  const queryError = new Error("synthetic query provider failure");
  const failingQueryProvider: EmbeddingsInterface<number[]> = {
    async embedDocuments(texts) { return queryProvider.embedDocuments(texts); },
    async embedQuery(text) {
      queryProvider.queryCalls += 1;
      queryProvider.queryInputs.push(text);
      throw queryError;
    },
  };
  const initialized = await initializeKnowledgeBase(FIXTURE_DIRECTORY, {
    documentEmbeddingProvider: documentProvider,
    queryEmbeddingProvider: failingQueryProvider,
    expectedDimensions: 4,
  });
  const retriever = createRetriever(initialized.store, { searchType: "similarity", k: 3 });
  const formatter = formatterRunnable();
  const composed = retriever.pipe(formatter.runnable);
  let retrievalErrorPreserved = false;
  try { await composed.invoke(QUESTION); } catch (error) { retrievalErrorPreserved = error === queryError; }

  const malformed = new Document({ pageContent: "valid text but missing pipeline metadata" });
  const formatterOnly = RunnableLambda.from((documents: Document[]) => formatContext(documents));
  let formatterErrorCode: string | undefined;
  try { await formatterOnly.invoke([malformed]); } catch (error) {
    if (error instanceof ContextFormattingError) formatterErrorCode = error.code;
  }
  const producer = RunnableLambda.from((_question: string) => [malformed]);
  let composedFormatterErrorCode: string | undefined;
  try { await producer.pipe(formatterOnly).invoke("synthetic question"); } catch (error) {
    if (error instanceof ContextFormattingError) composedFormatterErrorCode = error.code;
  }
  return {
    retrieval: {
      errorPreserved: retrievalErrorPreserved,
      documentProviderCalls: documentProvider.calls,
      queryAttempts: queryProvider.queryCalls,
      querySuccesses: queryProvider.successfulCalls,
      formatterInvocations: formatter.invocations,
      retries: 0,
      fallbackDocuments: false,
      records: initialized.store.memoryVectors.length,
    },
    formatter: { directErrorCode: formatterErrorCode, composedErrorCode: composedFormatterErrorCode },
  };
}

export async function runRunnableRetrievalIntegrationExperiment() {
  const { documentProvider, queryProvider } = createRetrievalIntegrationProviders();
  const initialized = await initializeKnowledgeBase(FIXTURE_DIRECTORY, {
    documentEmbeddingProvider: documentProvider,
    queryEmbeddingProvider: queryProvider,
    expectedDimensions: 4,
  });
  const storedRecordsVerified = verifyStoredRecords(initialized.store);
  const storedBefore = snapshotStore(initialized.store);
  const retrievers = {
    similarity: createRetriever(initialized.store, { searchType: "similarity", k: 3 }),
    mmr: createRetriever(initialized.store, { searchType: "mmr", k: 3, fetchK: 12, lambda: 0.5 }),
  };
  assert.equal(queryProvider.queryCalls, 0, "Retriever creation must not embed a query.");
  assert.equal(documentProvider.calls, 1);
  const constructionCounts = { document: documentProvider.calls - 1, query: queryProvider.queryCalls };
  const groups: Record<string, unknown> = {};
  const formatterCounts: Record<string, number> = {};

  for (const strategy of ["similarity", "mmr"] as const) {
    const composedFormatter = formatterRunnable();
    const queryBefore: number = queryProvider.queryCalls;
    const sequentialDocuments = await retrievers[strategy].invoke(QUESTION);
    const sequentialSnapshots = sequentialDocuments.map(snapshotDocument);
    let sequentialFormatterInvocations = 0;
    const sequentialFormat = (documents: Document[]) => {
      sequentialFormatterInvocations += 1;
      return formatContext(documents);
    };
    const sequential = sequentialFormat(sequentialDocuments);
    const composedRunnable = retrievers[strategy].pipe(composedFormatter.runnable);
    const formatterExecutionsBeforeInvoke = composedFormatter.invocations;
    const composed = await composedRunnable.invoke(QUESTION);
    assert.deepEqual(composed, sequential);
    assert.deepEqual(sequentialDocuments.map(snapshotDocument), sequentialSnapshots);
    assert.equal(queryProvider.queryCalls - queryBefore, 2);
    groups[strategy] = {
      retrievalOrder: sequentialDocuments.map((document) => stableChunkIdentifier(document.metadata)),
      sequential: outputSummary(sequential),
      composed: outputSummary(composed),
      exactFormattedContextAndSourcesMatch: true,
      sequentialFormatterInvocations,
      formatterExecutionsDuringCompositionConstruction: formatterExecutionsBeforeInvoke,
      composedFormatterInvocations: composedFormatter.invocations,
      queryCalls: 2,
      sourcePageContentMatchesRetrievedEvidence: composed.sources.every((source) => {
        const item = sequentialDocuments[source.retrievalPosition];
        return item?.pageContent === source.pageContent;
      }),
      sourceHeadingPathsAreIndependentCopies: sequential.sources.every((source) =>
        source.headingPath !== sequentialDocuments[source.retrievalPosition]?.metadata.headingPath),
    };
    formatterCounts[`${strategy}Composed`] = composedFormatter.invocations;
  }

  const budgetStart = queryProvider.queryCalls;
  const defaultFormatter = formatterRunnable();
  const constrainedFormatter = formatterRunnable(1900);
  const defaultChain = retrievers.similarity.pipe(defaultFormatter.runnable);
  const constrainedChain = retrievers.similarity.pipe(constrainedFormatter.runnable);
  const defaultOutput = await defaultChain.invoke(QUESTION);
  const constrainedOutput = await constrainedChain.invoke(QUESTION);
  const budgetResults = {
    default: outputSummary(defaultOutput),
    constrained: outputSummary(constrainedOutput),
    firstExcludedBlockChars: constrainedOutput.stats.exclusions[0]?.formattedBlockChars,
    excludedReason: constrainedOutput.stats.exclusions[0]?.reason,
    retrievalInvocations: queryProvider.queryCalls - budgetStart,
    documentEmbeddingCalls: documentProvider.calls - 1,
    formatterInvocations: defaultFormatter.invocations + constrainedFormatter.invocations,
  };
  assert.equal(defaultOutput.stats.contextChars, 2718);
  assert.equal(constrainedOutput.stats.contextChars, 1816);
  assert.equal(constrainedOutput.stats.remainingContextChars, 84);
  assert.equal(constrainedOutput.stats.exclusions[0]?.formattedBlockChars, 895);

  const storedAfter = snapshotStore(initialized.store);
  assert.deepEqual(storedAfter, storedBefore);
  assert.equal(verifyStoredRecords(initialized.store), storedRecordsVerified);
  const noDocumentReembedding = documentProvider.calls === 1;

  const failed = await runFailureExperiments();
  assert.equal(failed.retrieval.errorPreserved, true);
  assert.equal(failed.retrieval.formatterInvocations, 0);
  assert.equal(failed.formatter.directErrorCode, "INVALID_DOCUMENT");
  assert.equal(failed.formatter.composedErrorCode, "INVALID_DOCUMENT");

  return {
    ingestion: initialized.stats,
    storedRecordsVerified,
    initializationCalls: { document: documentProvider.calls, query: 0 },
    compositionConstructionCalls: constructionCounts,
    primaryComparison: groups,
    primaryQueryCalls: 4,
    budgetResults,
    budgetQueryCalls: queryProvider.queryCalls - 4,
    totalMainStoreQueryCalls: queryProvider.queryCalls,
    formatterInvocations: { ...formatterCounts, budgetDefault: defaultFormatter.invocations, budgetConstrained: constrainedFormatter.invocations },
    storedRecordsUnchanged: deepEqual(storedAfter, storedBefore),
    noDocumentReembedding,
    sourceMappingHeadingPathIsIndependent: true,
    failures: failed,
  };
}

function deepEqual(left: unknown, right: unknown) {
  try { assert.deepEqual(left, right); return true; } catch { return false; }
}

async function main() {
  const result = await runRunnableRetrievalIntegrationExperiment();
  assert.equal(result.primaryQueryCalls, 4);
  assert.equal(result.budgetQueryCalls, 2);
  assert.equal(result.noDocumentReembedding, true);
  assert.equal(result.storedRecordsUnchanged, true);
  console.log("Runnable retrieval-to-context offline integration (original synthetic fixtures)");
  console.log(`Ingestion: ${JSON.stringify(result.ingestion)}; independently verified records=${result.storedRecordsVerified}`);
  console.log(`Initialization calls: ${JSON.stringify(result.initializationCalls)}; composition construction calls=${JSON.stringify(result.compositionConstructionCalls)}`);
  console.log(`Primary explicit versus composed results: ${JSON.stringify(result.primaryComparison)}`);
  console.log(`Budget runs: ${JSON.stringify(result.budgetResults)}; query calls=${result.budgetQueryCalls}`);
  console.log(`Main store query calls total=${result.totalMainStoreQueryCalls}; formatter invocations=${JSON.stringify(result.formatterInvocations)}`);
  console.log(`Store integrity=${result.storedRecordsUnchanged}; no document re-embedding=${result.noDocumentReembedding}; source metadata copies=${result.sourceMappingHeadingPathIsIndependent}`);
  console.log(`Failure checks: ${JSON.stringify(result.failures)}`);
  console.log("All embedding providers are deterministic local fakes; no model inference occurs.");
}

const invokedPath = process.argv[1] ? path.resolve(process.argv[1]) : "";
if (invokedPath === fileURLToPath(import.meta.url)) {
  main().catch(() => {
    console.error("Runnable retrieval integration failed; fixture content and provider errors were omitted.");
    process.exitCode = 1;
  });
}
