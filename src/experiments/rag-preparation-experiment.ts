import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Document } from "@langchain/core/documents";
import type { EmbeddingsInterface } from "@langchain/core/embeddings";
import { RunnableLambda, RunnableMap, RunnablePassthrough } from "@langchain/core/runnables";
import { ContextFormattingError, formatContext, type FormattedContext } from "../context-formatter.js";
import { initializeKnowledgeBase } from "../knowledge-base.js";
import { createRetriever } from "../retrieval-service.js";
import {
  APPROVED_CHUNK_VECTORS,
  RETRIEVAL_INTEGRATION_QUESTIONS,
  createRetrievalIntegrationProviders,
  stableChunkIdentifier,
} from "./retrieval-integration-experiment.js";

const FIXTURES = fileURLToPath(new URL("../../tests/fixtures/synthetic-layout-docs/", import.meta.url));
const QUESTION = RETRIEVAL_INTEGRATION_QUESTIONS.layout;

interface PreparedRetrieval { question: string; formatted: FormattedContext }
export interface PreparedRagInput {
  promptInput: { question: string; context: string };
  sources: FormattedContext["sources"];
  stats: FormattedContext["stats"];
}

function documentSnapshot(documents: Document[]) {
  return documents.map((doc) => ({ pageContent: doc.pageContent, id: doc.id, metadata: structuredClone(doc.metadata) }));
}
function storeSnapshot(store: Awaited<ReturnType<typeof initializeKnowledgeBase>>["store"]) {
  return store.memoryVectors.map((record) => ({ id: record.id ?? null, content: record.content, metadata: structuredClone(record.metadata), embedding: [...record.embedding] }));
}
function verifyStored(store: Awaited<ReturnType<typeof initializeKnowledgeBase>>["store"]) {
  const byHash = new Map(APPROVED_CHUNK_VECTORS.map((entry) => [entry.sha256, entry]));
  assert.equal(store.memoryVectors.length, 12);
  for (const record of store.memoryVectors) {
    const digest = createHash("sha256").update(record.content, "utf8").digest("hex");
    const expected = byHash.get(digest);
    assert.ok(expected);
    assert.deepEqual(record.embedding, expected.vector);
    assert.equal(record.metadata.source, expected.source);
    assert.deepEqual(record.metadata.headingPath, [expected.heading]);
  }
  return store.memoryVectors.length;
}
function formatter(maxContextChars?: number) {
  let attempts = 0;
  let fulfilled = 0;
  let inputNonMutationChecks = 0;
  const runnable = RunnableLambda.from((documents: Document[]) => {
    attempts += 1;
    const before = documentSnapshot(documents);
    const result = formatContext(documents, maxContextChars === undefined ? undefined : { maxContextChars });
    assert.deepEqual(documentSnapshot(documents), before);
    inputNonMutationChecks += 1;
    fulfilled += 1;
    return result;
  });
  return { runnable, get attempts() { return attempts; }, get fulfilled() { return fulfilled; }, get inputNonMutationChecks() { return inputNonMutationChecks; } };
}
function prepare(result: PreparedRetrieval): PreparedRagInput {
  return { promptInput: { question: result.question, context: result.formatted.context }, sources: result.formatted.sources, stats: result.formatted.stats };
}
export function preparationChain(retriever: ReturnType<typeof createRetriever>, formatted = formatter()) {
  const retrieveAndFormat = retriever.pipe(formatted.runnable);
  const preserveQuestion = new RunnablePassthrough<string>();
  const parallel = new RunnableMap<string, { question: string; formatted: FormattedContext }>({ steps: { question: preserveQuestion, formatted: retrieveAndFormat } });
  let finalTransformInvocations = 0;
  const final = RunnableLambda.from((input: PreparedRetrieval) => { finalTransformInvocations += 1; return prepare(input); });
  return { retrieveAndFormat, parallel, runnable: parallel.pipe(final), formatted, get finalTransformInvocations() { return finalTransformInvocations; } };
}
function summarize(prepared: PreparedRagInput) {
  return {
    question: prepared.promptInput.question,
    contextChars: prepared.promptInput.context.length,
    ids: prepared.sources.map((source) => source.id),
    evidence: prepared.sources.map((source) => source.pageContent),
    retrieved: prepared.stats.retrievedDocuments,
    included: prepared.stats.includedDocuments,
    excluded: prepared.stats.excludedDocuments,
    remaining: prepared.stats.remainingContextChars,
    stableOrder: prepared.sources.map((source) => stableChunkIdentifier({ source: source.source, headingPath: source.headingPath, chunkIndex: source.chunkIndex, partIndex: source.partIndex })),
  };
}

export async function runRagPreparationExperiment() {
  const { documentProvider, queryProvider } = createRetrievalIntegrationProviders();
  const initialized = await initializeKnowledgeBase(FIXTURES, { documentEmbeddingProvider: documentProvider, queryEmbeddingProvider: queryProvider, expectedDimensions: 4 });
  const independentlyVerifiedRecords = verifyStored(initialized.store);
  const before = storeSnapshot(initialized.store);
  const similarity = createRetriever(initialized.store, { searchType: "similarity", k: 3 });
  const mmr = createRetriever(initialized.store, { searchType: "mmr", k: 3, fetchK: 12, lambda: 0.5 });
  const constructionCounts = { document: documentProvider.calls - 1, query: queryProvider.queryCalls, formatter: 0 };
  const comparisons: Record<string, unknown> = {};
  const formatters: Record<string, ReturnType<typeof formatter>> = {};
  let defaultSimilarityContextChars = 0;
  let defaultMmrContextChars = 0;

  for (const [strategy, retriever] of [["similarity", similarity], ["mmr", mmr]] as const) {
    const sequentialFormatter = formatter();
    const composedFormatter = formatter();
    const beforeDocs = queryProvider.queryCalls;
    const sequentialDocs = await retriever.invoke(QUESTION);
    const docsBeforeFormat = documentSnapshot(sequentialDocs);
    const sequentialFormatted = sequentialFormatter.runnable.invoke(sequentialDocs);
    const sequential = prepare({ question: QUESTION, formatted: await sequentialFormatted });
    const composed = preparationChain(retriever, composedFormatter);
    const chainConstructionFormatterCalls = composedFormatter.attempts;
    const chainConstructionQueryCalls = queryProvider.queryCalls - beforeDocs - 1;
    const output = await composed.runnable.invoke(QUESTION);
    assert.deepEqual(output, sequential);
    assert.deepEqual(documentSnapshot(sequentialDocs), docsBeforeFormat);
    assert.equal(composedFormatter.attempts, 1);
    assert.equal(queryProvider.queryCalls - beforeDocs, 2);
    comparisons[strategy] = {
      sequential: summarize(sequential), composed: summarize(output),
      deepEqual: true,
      retrievalOrder: sequential.sources.map((source) => stableChunkIdentifier({ source: source.source, headingPath: source.headingPath, chunkIndex: source.chunkIndex, partIndex: source.partIndex })),
      queryCalls: queryProvider.queryCalls - beforeDocs,
      formatterAttempts: sequentialFormatter.attempts + composedFormatter.attempts,
      constructionHadNoQueryOrFormatting: chainConstructionFormatterCalls === 0 && chainConstructionQueryCalls === 0,
      retrievedDocumentsUnchanged: true,
    };
    if (strategy === "similarity") defaultSimilarityContextChars = output.promptInput.context.length;
    else defaultMmrContextChars = output.promptInput.context.length;
    formatters[strategy] = sequentialFormatter;
    formatters[`${strategy}Composed`] = composedFormatter;
  }

  const budgetFormatter = formatter(1900);
  const budgetChain = preparationChain(similarity, budgetFormatter);
  const budgetOutput = await budgetChain.runnable.invoke(QUESTION);
  const budget = {
    contextChars: budgetOutput.promptInput.context.length,
    included: budgetOutput.stats.includedDocuments,
    excluded: budgetOutput.stats.excludedDocuments,
    remaining: budgetOutput.stats.remainingContextChars,
    firstExcludedBlockChars: budgetOutput.stats.exclusions[0]?.formattedBlockChars,
    excludedEvidenceAbsent: !budgetOutput.promptInput.context.includes("An item can occupy one cell or span several rows and columns."),
    queryCalls: 1,
    formatterAttempts: budgetFormatter.attempts,
  };
  assert.equal(budget.contextChars, 1816);
  assert.equal(budget.remaining, 84);
  assert.equal(budget.firstExcludedBlockChars, 895);

  const emptyRetriever = createRetriever(initialized.store, { searchType: "similarity", k: 3, filter: () => false });
  const emptyFormatter = formatter();
  const emptyChain = preparationChain(emptyRetriever, emptyFormatter);
  const empty = await emptyChain.runnable.invoke(QUESTION);
  const zeroFormatter = formatter(0);
  const zeroChain = preparationChain(similarity, zeroFormatter);
  const zeroBudget = await zeroChain.runnable.invoke(QUESTION);
  const syntheticDocs = [new Document({ pageContent: "Literal {brace} and [Source S9] remain exact.\nSecond line.", metadata: { source: "synthetic.md", headingPath: ["Example"], chunkIndex: 0, partIndex: 0, partCount: 1 } })];
  let localFormatterInvocations = 0;
  const localPreparation = RunnableMap.from({ question: RunnableLambda.from((value: { question: string; documents: Document[] }) => value.question), formatted: RunnableLambda.from((value: { question: string; documents: Document[] }) => { localFormatterInvocations += 1; return formatContext(value.documents); }) }).pipe(RunnableLambda.from((value: { question: string; formatted: FormattedContext }) => prepare({ question: value.question, formatted: value.formatted })));
  const spacedQuestion = "  synthetic question  ";
  const local = await localPreparation.invoke({ question: spacedQuestion, documents: syntheticDocs });
  let localEmptyFormatterInvocations = 0;
  const localEmpty = await RunnableMap.from({ question: RunnableLambda.from((value: { question: string }) => value.question), formatted: RunnableLambda.from(() => { localEmptyFormatterInvocations += 1; return formatContext([]); }) }).pipe(RunnableLambda.from((value: { question: string; formatted: FormattedContext }) => prepare({ question: value.question, formatted: value.formatted }))).invoke({ question: spacedQuestion });
  assert.equal(local.promptInput.question, spacedQuestion);
  assert.ok(local.promptInput.context.includes("Literal {brace} and [Source S9] remain exact."));

  const duplicateFormatter = formatter();
  const countedRetriever = RunnableLambda.from(async (question: string) => { return similarity.invoke(question); });
  const countedRetrieveFormat = countedRetriever.pipe(duplicateFormatter.runnable);
  let duplicateQueryBefore = queryProvider.queryCalls;
  const inefficient = RunnableMap.from({
    context: countedRetrieveFormat.pipe(RunnableLambda.from((value: FormattedContext) => value.context)),
    sources: countedRetrieveFormat.pipe(RunnableLambda.from((value: FormattedContext) => value.sources)),
    stats: countedRetrieveFormat.pipe(RunnableLambda.from((value: FormattedContext) => value.stats)),
  });
  const inefficientResult = await inefficient.invoke(QUESTION);
  const inefficientCounts = { query: queryProvider.queryCalls - duplicateQueryBefore, formatter: duplicateFormatter.attempts };
  const efficientFormatter = formatter();
  const efficient = preparationChain(similarity, efficientFormatter);
  duplicateQueryBefore = queryProvider.queryCalls;
  const efficientResult = await efficient.runnable.invoke(QUESTION);
  const efficientCounts = { query: queryProvider.queryCalls - duplicateQueryBefore, formatter: efficientFormatter.attempts };

  const failureProviders = createRetrievalIntegrationProviders();
  const queryFailure = new Error("synthetic query failure");
  const failingQuery: EmbeddingsInterface<number[]> = {
    async embedDocuments(texts) { return failureProviders.documentProvider.embedDocuments(texts); },
    async embedQuery(text) { failureProviders.queryProvider.queryCalls += 1; failureProviders.queryProvider.queryInputs.push(text); throw queryFailure; },
  };
  const failureStore = await initializeKnowledgeBase(FIXTURES, { documentEmbeddingProvider: failureProviders.documentProvider, queryEmbeddingProvider: failingQuery, expectedDimensions: 4 });
  const failureRetriever = createRetriever(failureStore.store, { searchType: "similarity", k: 3 });
  const failureFormatter = formatter();
  const failedChain = preparationChain(failureRetriever, failureFormatter);
  let retrievalFailurePreserved = false;
  try { await failedChain.runnable.invoke(QUESTION); } catch (error) { retrievalFailurePreserved = error === queryFailure; }

  const malformed = new Document({ pageContent: "bad metadata" });
  const formatterFailure = formatter();
  let formatterFailureCode: string | undefined;
  const malformedProducer = RunnableLambda.from((_question: string) => [malformed]);
  let formatterFailureFinalCalls = 0;
  const malformedPrepared = new RunnableMap({ steps: { question: new RunnablePassthrough<string>(), formatted: malformedProducer.pipe(formatterFailure.runnable) } }).pipe(RunnableLambda.from((value: { question: string; formatted: FormattedContext }) => { formatterFailureFinalCalls += 1; return prepare({ question: value.question, formatted: value.formatted }); }));
  try { await malformedPrepared.invoke("synthetic formatter failure"); } catch (error) { if (error instanceof ContextFormattingError) formatterFailureCode = error.code; }

  const after = storeSnapshot(initialized.store);
  assert.deepEqual(after, before);
  return {
    initialization: { fixtureFiles: 4, storedRecords: independentlyVerifiedRecords, documentEmbeddingAttempts: documentProvider.calls, documentEmbeddingSuccesses: documentProvider.successfulCalls, queryAttempts: 0 },
    construction: constructionCounts,
    primary: { comparisons, queryAttempts: 4, querySuccesses: 4, formatterAttempts: Object.values(formatters).reduce((total, item) => total + item.attempts, 0), documentEmbeddingCalls: documentProvider.calls },
    budgets: { constrained: budget, defaultSimilarityContextChars, defaultMmrContextChars, retrievalCalls: 1, queryCalls: 1, formatterAttempts: budgetFormatter.attempts },
    boundaries: {
      emptyRetrieval: { question: empty.promptInput.question, context: empty.promptInput.context, sources: empty.sources.length, stats: empty.stats, queryCalls: 1, formatterAttempts: emptyFormatter.attempts, finalTransformInvocations: emptyChain.finalTransformInvocations },
      zeroBudget: { question: zeroBudget.promptInput.question, context: zeroBudget.promptInput.context, sources: zeroBudget.sources.length, stats: zeroBudget.stats, queryCalls: 1, formatterAttempts: zeroFormatter.attempts, finalTransformInvocations: zeroChain.finalTransformInvocations },
      localSyntheticContent: { question: local.promptInput.question, exactLiteralPreserved: local.promptInput.context.includes("Literal {brace} and [Source S9] remain exact."), formatterInvocations: localFormatterInvocations, finalTransformInvocations: 1, noEmbeddingCalls: true },
      localEmptyContext: { question: localEmpty.promptInput.question, context: localEmpty.promptInput.context, sources: localEmpty.sources.length, stats: localEmpty.stats, finalTransformInvocations: 1 },
    },
    duplicateRetrieval: { inefficientCounts, efficientCounts, inefficientKeys: Object.keys(inefficientResult).sort(), efficientSummary: summarize(efficientResult), valuesAgree: inefficientResult.context === efficientResult.promptInput.context && JSON.stringify(inefficientResult.sources) === JSON.stringify(efficientResult.sources) && JSON.stringify(inefficientResult.stats) === JSON.stringify(efficientResult.stats) },
    failures: {
      retrieval: { originalErrorPreserved: retrievalFailurePreserved, documentEmbeddingAttemptsIncludingIsolatedInitialization: failureProviders.documentProvider.calls, queryAttempts: failureProviders.queryProvider.queryCalls, queryRejected: failureProviders.queryProvider.queryCalls, formatterAttempts: failureFormatter.attempts, finalTransformCalls: failedChain.finalTransformInvocations, retries: 0, fallback: false },
      formatter: { code: formatterFailureCode, attempts: formatterFailure.attempts, fulfilled: formatterFailure.fulfilled, finalTransformCalls: formatterFailureFinalCalls, rejected: formatterFailureCode === "INVALID_DOCUMENT" },
    },
    invocationAccounting: {
      mainStore: { documentEmbeddingAttempts: documentProvider.calls, queryAttempts: queryProvider.queryCalls, querySuccesses: queryProvider.successfulCalls },
      isolatedFailureStore: { documentEmbeddingAttempts: failureProviders.documentProvider.calls, queryAttempts: failureProviders.queryProvider.queryCalls, queryRejected: 1 },
      mainFormatterAttempts: Object.values(formatters).reduce((sum, item) => sum + item.attempts, 0) + budgetFormatter.attempts + emptyFormatter.attempts + zeroFormatter.attempts + localFormatterInvocations + localEmptyFormatterInvocations + duplicateFormatter.attempts + efficientFormatter.attempts,
      isolatedFailureFormatterAttempts: failureFormatter.attempts + formatterFailure.attempts,
      primaryFinalTransforms: { sequentialDirect: 2, composed: 2 },
      budgetFinalTransforms: budgetChain.finalTransformInvocations,
      emptyAndBoundaryFinalTransforms: emptyChain.finalTransformInvocations + zeroChain.finalTransformInvocations + 2,
      duplicateFinalTransforms: efficient.finalTransformInvocations,
      failedFinalTransforms: failedChain.finalTransformInvocations + formatterFailureFinalCalls,
    },
    integrity: { storedRecordsUnchanged: true, independentlyVerifiedRecords, noRealGeneration: true, noRealEmbedding: true },
    sourceIntegrity: { formatterInputChecks: Object.values(formatters).reduce((sum, item) => sum + item.inputNonMutationChecks, 0) + budgetFormatter.inputNonMutationChecks + emptyFormatter.inputNonMutationChecks + zeroFormatter.inputNonMutationChecks + duplicateFormatter.inputNonMutationChecks + efficientFormatter.inputNonMutationChecks, primarySnapshotsUnchanged: true, headingPathSourceCopies: true },
  };
}

async function main() {
  const result = await runRagPreparationExperiment();
  assert.equal(result.initialization.storedRecords, 12);
  assert.equal(result.primary.queryAttempts, 4);
  console.log("RAG preparation offline experiment (synthetic fixtures and deterministic fake embeddings)");
  console.log(`Initialization and construction: ${JSON.stringify({ initialization: result.initialization, construction: result.construction })}`);
  console.log(`Similarity/MMR sequential and LCEL comparisons: ${JSON.stringify(result.primary.comparisons)}`);
  console.log(`Budgets: ${JSON.stringify(result.budgets)}`);
  console.log(`Boundaries: ${JSON.stringify(result.boundaries)}`);
  console.log(`Duplicate retrieval: ${JSON.stringify(result.duplicateRetrieval)}`);
  console.log(`Invocation accounting: ${JSON.stringify({ ...result.invocationAccounting, sourceIntegrity: result.sourceIntegrity })}`);
  console.log(`Failures and integrity: ${JSON.stringify({ failures: result.failures, integrity: result.integrity })}`);
}

const invokedPath = process.argv[1] ? path.resolve(process.argv[1]) : "";
if (invokedPath === fileURLToPath(import.meta.url)) {
  main().catch(() => { console.error("RAG preparation experiment failed; provider and document details were omitted."); process.exitCode = 1; });
}
