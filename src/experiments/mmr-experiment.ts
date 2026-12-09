import assert from "node:assert/strict";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Document } from "@langchain/core/documents";
import type { EmbeddingsInterface } from "@langchain/core/embeddings";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { cosineSimilarity } from "../similarity.js";

export const MMR_QUESTION = "How do I create a responsive grid layout with appropriate spacing?";
export const MMR_QUERY_VECTOR = [1, 0, 0, 0] as const;
export const RELEVANT_CATEGORIES = ["grid-columns", "responsive-design", "spacing"] as const;

export interface MmrRecord {
  id: string;
  category: string;
  content: string;
  source: string;
  vector: readonly number[];
}

export const MMR_RECORDS: readonly MmrRecord[] = [
  { id: "grid-template-columns", category: "grid-columns", content: "Grid template columns define the tracks used to arrange grid items in columns.", source: "synthetic/grid-template-columns.md", vector: [0.98, 0.20, 0, 0] },
  { id: "equal-width-grid-columns", category: "grid-columns", content: "Equal-width grid columns share available space across a repeated set of tracks.", source: "synthetic/equal-width-grid-columns.md", vector: [0.97, 0.24, 0, 0] },
  { id: "grid-columns-example", category: "grid-columns", content: "A grid columns example places content into multiple tracks in a grid layout.", source: "synthetic/grid-columns-example.md", vector: [0.95, 0.31, 0.01, 0] },
  { id: "responsive-breakpoints", category: "responsive-design", content: "Responsive breakpoints apply different layouts when the viewport reaches selected widths.", source: "synthetic/responsive-breakpoints.md", vector: [0.86, 0, 0.51, 0] },
  { id: "mobile-first-grid", category: "responsive-design", content: "A mobile-first grid starts with a narrow layout and adds columns at wider breakpoints.", source: "synthetic/mobile-first-grid.md", vector: [0.80, 0.06, 0.60, 0] },
  { id: "grid-gap", category: "spacing", content: "A grid gap controls the spacing between rows and columns in a grid.", source: "synthetic/grid-gap.md", vector: [0.78, 0, 0.16, 0.62] },
  { id: "responsive-spacing", category: "spacing", content: "Responsive spacing can change between viewport sizes using breakpoint-specific utilities.", source: "synthetic/responsive-spacing.md", vector: [0.73, 0.02, 0.15, 0.67] },
  { id: "font-weight-utilities", category: "typography-unrelated", content: "Font weight utilities control how heavy or light text appears.", source: "synthetic/font-weight-utilities.md", vector: [0.25, 0, 0, 0.97] },
];

export interface MmrFakeProvider extends EmbeddingsInterface<number[]> {
  embedDocumentsCalls: number;
  embedQueryCalls: number;
  documentTextsProcessed: number;
  queryInputs: string[];
}

export function createMmrDocuments(): Document[] {
  return MMR_RECORDS.map((record) => new Document({
    pageContent: record.content,
    id: record.id,
    metadata: { recordKey: record.id, source: record.source, category: record.category },
  }));
}

export function createMmrProvider(): MmrFakeProvider {
  const documentVectors = new Map(MMR_RECORDS.map((record) => [record.content, record.vector]));
  return {
    embedDocumentsCalls: 0,
    embedQueryCalls: 0,
    documentTextsProcessed: 0,
    queryInputs: [],
    async embedDocuments(texts) {
      this.embedDocumentsCalls += 1;
      this.documentTextsProcessed += texts.length;
      return texts.map((text) => {
        const vector = documentVectors.get(text);
        if (!vector) throw new Error("Unknown MMR synthetic document input.");
        return [...vector];
      });
    },
    async embedQuery(text) {
      this.embedQueryCalls += 1;
      this.queryInputs.push(text);
      if (text !== MMR_QUESTION) throw new Error("Unknown MMR synthetic query input.");
      return [...MMR_QUERY_VECTOR];
    },
  };
}

export async function createMmrScenario(order: readonly number[] = MMR_RECORDS.map((_, index) => index)) {
  const documents = createMmrDocuments();
  const provider = createMmrProvider();
  const store = new MemoryVectorStore(provider);
  await store.addVectors(order.map((index) => [...MMR_RECORDS[index]!.vector]), order.map((index) => documents[index]!));
  return { documents, provider, store };
}

export interface MmrTraceCandidate {
  id: string;
  queryCosine: number;
  maxRedundancy: number;
  objective: number;
}

export interface MmrReferenceResult {
  candidatePool: Array<{ id: string; queryCosine: number }>;
  selected: MmrRecord[];
  trace: Array<{ round: number; candidates: MmrTraceCandidate[]; winnerId: string }>;
}

/** Independent greedy reference over fixture vectors; it does not invoke LangChain's MMR code. */
export function rankAndSelectMmrReference(options: {
  queryVector?: readonly number[];
  k: number;
  fetchK: number;
  lambda: number;
  filter?: (record: MmrRecord) => boolean;
  records?: readonly MmrRecord[];
}): MmrReferenceResult {
  const records = options.records ?? MMR_RECORDS;
  const queryVector = options.queryVector ?? MMR_QUERY_VECTOR;
  const candidatePool = records
    .map((record, insertionIndex) => ({ record, insertionIndex, queryCosine: cosineSimilarity([...record.vector], [...queryVector]) }))
    .filter(({ record }) => options.filter?.(record) ?? true)
    .sort((left, right) => {
      const difference = right.queryCosine - left.queryCosine;
      return difference === 0 ? left.insertionIndex - right.insertionIndex : difference;
    })
    .slice(0, options.fetchK);

  const selected = candidatePool.length > 0 ? [candidatePool[0]!.record] : [];
  const trace: MmrReferenceResult["trace"] = [];
  while (selected.length < Math.min(options.k, candidatePool.length)) {
    const candidates: MmrTraceCandidate[] = candidatePool
      .filter(({ record }) => !selected.includes(record))
      .map(({ record, queryCosine }) => {
        const maxRedundancy = Math.max(...selected.map((chosen) => cosineSimilarity([...record.vector], [...chosen.vector])));
        return {
          id: record.id,
          queryCosine,
          maxRedundancy,
          objective: options.lambda * queryCosine - (1 - options.lambda) * maxRedundancy,
        };
      });
    let winner: MmrTraceCandidate | undefined;
    for (const candidate of candidates) if (!winner || candidate.objective > winner.objective) winner = candidate;
    if (!winner) break;
    const winningRecord = candidatePool.find(({ record }) => record.id === winner!.id)!.record;
    trace.push({ round: trace.length + 1, candidates, winnerId: winner.id });
    selected.push(winningRecord);
  }

  return {
    candidatePool: candidatePool.map(({ record, queryCosine }) => ({ id: record.id, queryCosine })),
    selected,
    trace,
  };
}

export interface MmrMetrics {
  ids: string[];
  categories: string[];
  queryCosines: number[];
  averageQueryCosine: number | null;
  averagePairwiseCosine: number | null;
  distinctCategoryCount: number;
  relevantTopicCoverage: { covered: number; total: 3; ratio: number };
  unrelatedTopicSelected: boolean;
}

export function calculateMmrMetrics(ids: readonly string[], records: readonly MmrRecord[] = MMR_RECORDS): MmrMetrics {
  const byId = new Map(records.map((record) => [record.id, record]));
  const selected = ids.map((id) => {
    const record = byId.get(id);
    if (!record) throw new Error(`Unknown MMR metric record: ${id}`);
    return record;
  });
  const queryCosines = selected.map((record) => cosineSimilarity([...record.vector], [...MMR_QUERY_VECTOR]));
  const pairwise: number[] = [];
  for (let left = 0; left < selected.length; left += 1) {
    for (let right = left + 1; right < selected.length; right += 1) {
      pairwise.push(cosineSimilarity([...selected[left]!.vector], [...selected[right]!.vector]));
    }
  }
  const categories = [...new Set(selected.map((record) => record.category))];
  const covered = RELEVANT_CATEGORIES.filter((category) => categories.includes(category)).length;
  return {
    ids: selected.map((record) => record.id),
    categories,
    queryCosines,
    averageQueryCosine: queryCosines.length ? queryCosines.reduce((sum, score) => sum + score, 0) / queryCosines.length : null,
    averagePairwiseCosine: pairwise.length ? pairwise.reduce((sum, score) => sum + score, 0) / pairwise.length : null,
    distinctCategoryCount: categories.length,
    relevantTopicCoverage: { covered, total: 3, ratio: covered / 3 },
    unrelatedTopicSelected: categories.includes("typography-unrelated"),
  };
}

const snapshotCalls = (provider: MmrFakeProvider) => ({ document: provider.embedDocumentsCalls, query: provider.embedQueryCalls });
async function captureOperation<T>(provider: MmrFakeProvider, operation: () => Promise<T>) {
  const before = snapshotCalls(provider);
  const value = await operation();
  const after = snapshotCalls(provider);
  return { value, calls: { document: after.document - before.document, query: after.query - before.query } };
}
const documentIds = (documents: readonly Document[]) => documents.map((document) => document.metadata.recordKey as string);
function summarize(reference: MmrReferenceResult) { return calculateMmrMetrics(reference.selected.map((record) => record.id)); }

export async function runMmrExperiment() {
  const { store, provider, documents } = await createMmrScenario();
  const initialCalls = snapshotCalls(provider);
  const similarityRetriever = store.asRetriever({ k: 3 });
  const mmrRetriever = store.asRetriever({ k: 3, searchType: "mmr", searchKwargs: { fetchK: 8, lambda: 0.5 } });
  const creationCalls = { document: provider.embedDocumentsCalls - initialCalls.document, query: provider.embedQueryCalls - initialCalls.query };
  const similarity = await captureOperation(provider, () => similarityRetriever.invoke(MMR_QUESTION));
  const similarityReference = await captureOperation(provider, () => store.similaritySearchWithScore(MMR_QUESTION, 3));
  const mmrBaseline = await captureOperation(provider, () => mmrRetriever.invoke(MMR_QUESTION));

  const lambdaResults: Record<string, { metrics: MmrMetrics; calls: { document: number; query: number }; reference: MmrReferenceResult }> = {};
  for (const lambda of [0, 0.25, 0.5, 0.75, 1]) {
    const operation = await captureOperation(provider, () => store.asRetriever({ k: 3, searchType: "mmr", searchKwargs: { fetchK: 8, lambda } }).invoke(MMR_QUESTION));
    const reference = rankAndSelectMmrReference({ k: 3, fetchK: 8, lambda });
    lambdaResults[String(lambda)] = { metrics: calculateMmrMetrics(documentIds(operation.value)), calls: operation.calls, reference };
  }

  const fetchResults: Record<string, { metrics: MmrMetrics; calls: { document: number; query: number }; reference: MmrReferenceResult }> = {};
  for (const fetchK of [3, 5, 8]) {
    const operation = await captureOperation(provider, () => store.asRetriever({ k: 3, searchType: "mmr", searchKwargs: { fetchK, lambda: 0.5 } }).invoke(MMR_QUESTION));
    const reference = rankAndSelectMmrReference({ k: 3, fetchK, lambda: 0.5 });
    fetchResults[String(fetchK)] = { metrics: calculateMmrMetrics(documentIds(operation.value)), calls: operation.calls, reference };
  }

  const filter = (document: Document) => document.metadata.category !== "grid-columns";
  const filteredOperation = await captureOperation(provider, () => store.asRetriever({ k: 3, filter, searchType: "mmr", searchKwargs: { fetchK: 3, lambda: 0.5 } }).invoke(MMR_QUESTION));
  const filteredReference = rankAndSelectMmrReference({ k: 3, fetchK: 3, lambda: 0.5, filter: (record) => record.category !== "grid-columns" });

  const repeatedRetriever = store.asRetriever({ k: 3, searchType: "mmr", searchKwargs: { fetchK: 8, lambda: 0.5 } });
  const repeatedStart = snapshotCalls(provider);
  const repeatedFirst = await repeatedRetriever.invoke(MMR_QUESTION);
  const repeatedSecond = await repeatedRetriever.invoke(MMR_QUESTION);
  const repeatedCalls = { document: provider.embedDocumentsCalls - repeatedStart.document, query: provider.embedQueryCalls - repeatedStart.query };
  const secondRetrieverCreationStart = snapshotCalls(provider);
  const secondRetriever = store.asRetriever({ k: 3, searchType: "mmr", searchKwargs: { fetchK: 8, lambda: 0.5 } });
  const secondRetrieverCreationCalls = { document: provider.embedDocumentsCalls - secondRetrieverCreationStart.document, query: provider.embedQueryCalls - secondRetrieverCreationStart.query };
  const secondRetrieverInvoke = await captureOperation(provider, () => secondRetriever.invoke(MMR_QUESTION));

  const edgeK1 = await captureOperation(provider, () => store.asRetriever({ k: 1, searchType: "mmr", searchKwargs: { fetchK: 8, lambda: 0.5 } }).invoke(MMR_QUESTION));
  const edgeFetchLessThanK = await captureOperation(provider, () => store.asRetriever({ k: 3, searchType: "mmr", searchKwargs: { fetchK: 1, lambda: 0.5 } }).invoke(MMR_QUESTION));
  const edgeKGreaterThanCandidates = await captureOperation(provider, () => store.asRetriever({ k: 10, searchType: "mmr", searchKwargs: { fetchK: 3, lambda: 0.5 } }).invoke(MMR_QUESTION));
  const edgeFetchGreaterThanStore = await captureOperation(provider, () => store.asRetriever({ k: 3, searchType: "mmr", searchKwargs: { fetchK: 20, lambda: 0.5 } }).invoke(MMR_QUESTION));

  const defaultRetriever = store.asRetriever({ searchType: "mmr" });
  const defaultOperation = await captureOperation(provider, () => defaultRetriever.invoke(MMR_QUESTION));
  const defaultExplicit = await captureOperation(provider, () => store.asRetriever({ k: 4, searchType: "mmr", searchKwargs: { fetchK: 20, lambda: 0.5 } }).invoke(MMR_QUESTION));
  const defaultLambdaOne = await captureOperation(provider, () => store.asRetriever({ k: 4, searchType: "mmr", searchKwargs: { fetchK: 20, lambda: 1 } }).invoke(MMR_QUESTION));

  const invalidKCounts: Record<string, number> = {};
  const invalidKCalls: Record<string, { document: number; query: number }> = {};
  for (const [label, k] of [["0", 0], ["-1", -1], ["1.5", 1.5], ["NaN", Number.NaN], ["Infinity", Number.POSITIVE_INFINITY]] as const) {
    const operation = await captureOperation(provider, () => store.maxMarginalRelevanceSearch(MMR_QUESTION, { k, fetchK: 8, lambda: 0.5 }));
    invalidKCounts[label] = operation.value.length;
    invalidKCalls[label] = operation.calls;
  }
  const invalidFetchCounts: Record<string, number> = {};
  const invalidFetchCalls: Record<string, { document: number; query: number }> = {};
  for (const [label, fetchK] of [["0", 0], ["-1", -1], ["1.5", 1.5], ["NaN", Number.NaN], ["Infinity", Number.POSITIVE_INFINITY]] as const) {
    const operation = await captureOperation(provider, () => store.maxMarginalRelevanceSearch(MMR_QUESTION, { k: 3, fetchK, lambda: 0.5 }));
    invalidFetchCounts[label] = operation.value.length;
    invalidFetchCalls[label] = operation.calls;
  }
  const outOfRangeLambda = await captureOperation(provider, () => store.maxMarginalRelevanceSearch(MMR_QUESTION, { k: 3, fetchK: 8, lambda: 2 }));

  const emptyScenario = await createMmrScenario([]);
  const emptyRetriever = emptyScenario.store.asRetriever({ k: 3, searchType: "mmr" });
  const emptyOperation = await captureOperation(emptyScenario.provider, () => emptyRetriever.invoke(MMR_QUESTION));

  const tieDocs = createMmrDocuments().slice(0, 3);
  const tieProvider = createMmrProvider();
  const tieStore = new MemoryVectorStore(tieProvider);
  await tieStore.addVectors(tieDocs.map(() => [1, 0, 0, 0]), tieDocs);
  const tieFullOperation = await captureOperation(tieProvider, () => tieStore.asRetriever({ k: 3, searchType: "mmr", searchKwargs: { fetchK: 3, lambda: 0.5 } }).invoke(MMR_QUESTION));
  const tieTopKOperation = await captureOperation(tieProvider, () => tieStore.asRetriever({ k: 2, searchType: "mmr", searchKwargs: { fetchK: 3, lambda: 0.5 } }).invoke(MMR_QUESTION));
  const tieFull = tieFullOperation.value;
  const tieTopK = tieTopKOperation.value;

  const failureScenario = await createMmrScenario();
  const expectedFailure = new Error("deterministic synthetic MMR query failure");
  failureScenario.provider.embedQuery = async () => { failureScenario.provider.embedQueryCalls += 1; throw expectedFailure; };
  let failure: unknown;
  try { await failureScenario.store.asRetriever({ k: 3, searchType: "mmr" }).invoke(MMR_QUESTION); } catch (error) { failure = error; }

  const baselineReference = rankAndSelectMmrReference({ k: 3, fetchK: 8, lambda: 0.5 });
  const referenceAgreement = {
    similarityIds: documentIds(similarity.value),
    similarityReferenceIds: documentIds(similarityReference.value.map(([document]) => document)),
    mmrIds: documentIds(mmrBaseline.value),
    mmrReferenceIds: baselineReference.selected.map((record) => record.id),
    lambda: Object.fromEntries(Object.entries(lambdaResults).map(([key, value]) => [key, { actual: value.metrics.ids, reference: value.reference.selected.map((record) => record.id) }])),
    fetchK: Object.fromEntries(Object.entries(fetchResults).map(([key, value]) => [key, { actual: value.metrics.ids, reference: value.reference.selected.map((record) => record.id) }])),
    filtered: { actual: documentIds(filteredOperation.value), reference: filteredReference.selected.map((record) => record.id) },
  };

  const operations = {
    storePopulation: initialCalls,
    retrieverCreation: creationCalls,
    similarity: similarity.calls,
    similarityScoredReference: similarityReference.calls,
    mmrBaseline: mmrBaseline.calls,
    lambdaComparisons: Object.fromEntries(Object.entries(lambdaResults).map(([key, value]) => [key, value.calls])),
    candidatePoolComparisons: Object.fromEntries(Object.entries(fetchResults).map(([key, value]) => [key, value.calls])),
    filteredMmr: filteredOperation.calls,
    repeatedMmr: repeatedCalls,
    secondRetrieverCreation: secondRetrieverCreationCalls,
    secondRetrieverInvocation: secondRetrieverInvoke.calls,
    edgeK1: edgeK1.calls,
    edgeFetchLessThanK: edgeFetchLessThanK.calls,
    edgeKGreaterThanCandidates: edgeKGreaterThanCandidates.calls,
    edgeFetchGreaterThanStore: edgeFetchGreaterThanStore.calls,
    defaultMmr: defaultOperation.calls,
    defaultExplicitMmr: defaultExplicit.calls,
    defaultLambdaOne: defaultLambdaOne.calls,
    emptyMmr: emptyOperation.calls,
    invalidParameters: {
      k: invalidKCalls,
      fetchK: invalidFetchCalls,
      outOfRangeLambda: outOfRangeLambda.calls,
    },
    failureMmr: { document: 0, query: failureScenario.provider.embedQueryCalls },
  };
  const totalCalls = snapshotCalls(provider);

  return {
    records: MMR_RECORDS,
    documents,
    provider,
    store,
    operations,
    similarity: { ids: documentIds(similarity.value), metrics: calculateMmrMetrics(documentIds(similarity.value)), calls: similarity.calls, scores: similarityReference.value.map(([document, score]) => ({ id: document.metadata.recordKey as string, score })), scoredCalls: similarityReference.calls },
    mmrBaseline: { ids: documentIds(mmrBaseline.value), metrics: calculateMmrMetrics(documentIds(mmrBaseline.value)), calls: mmrBaseline.calls, reference: baselineReference },
    lambdaResults,
    fetchResults,
    filtering: { ids: documentIds(filteredOperation.value), metrics: calculateMmrMetrics(documentIds(filteredOperation.value)), calls: filteredOperation.calls, reference: filteredReference },
    repeated: { first: documentIds(repeatedFirst), second: documentIds(repeatedSecond), calls: repeatedCalls, secondRetriever: documentIds(secondRetrieverInvoke.value), secondRetrieverCalls: secondRetrieverInvoke.calls, storedCount: store.memoryVectors.length },
    edges: {
      k1: documentIds(edgeK1.value), k1Calls: edgeK1.calls,
      fetchLessThanK: documentIds(edgeFetchLessThanK.value), fetchLessThanKCalls: edgeFetchLessThanK.calls,
      kGreaterThanCandidates: documentIds(edgeKGreaterThanCandidates.value), kGreaterThanCandidatesCalls: edgeKGreaterThanCandidates.calls,
      fetchGreaterThanStore: documentIds(edgeFetchGreaterThanStore.value), fetchGreaterThanStoreCalls: edgeFetchGreaterThanStore.calls,
      default: { k: defaultRetriever.k, searchKwargs: defaultRetriever.searchKwargs, ids: documentIds(defaultOperation.value), calls: defaultOperation.calls },
      defaultExplicitEquivalent: documentIds(defaultExplicit.value).join(",") === documentIds(defaultOperation.value).join(","), defaultExplicitCalls: defaultExplicit.calls,
      defaultLambdaOneDifferent: documentIds(defaultLambdaOne.value).join(",") !== documentIds(defaultOperation.value).join(","),
      defaultLambdaOneCalls: defaultLambdaOne.calls,
      empty: { ids: documentIds(emptyOperation.value), calls: emptyOperation.calls },
      ties: { fullIds: documentIds(tieFull), fullCalls: tieFullOperation.calls, topKIds: documentIds(tieTopK), topKCalls: tieTopKOperation.calls, expectedIds: tieDocs.map((doc) => doc.metadata.recordKey as string) },
      failure: { caughtSameError: failure === expectedFailure, calls: { document: failureScenario.provider.embedDocumentsCalls, query: failureScenario.provider.embedQueryCalls } },
      invalidParameters: { kCounts: invalidKCounts, kCalls: invalidKCalls, fetchKCounts: invalidFetchCounts, fetchKCalls: invalidFetchCalls, outOfRangeLambdaCount: outOfRangeLambda.value.length, outOfRangeLambdaCalls: outOfRangeLambda.calls },
    },
    referenceAgreement,
    cumulativeCalls: totalCalls,
  };
}

function fmt(value: number | null): string { return value === null ? "n/a" : value.toFixed(6); }
function fmtMetrics(metrics: MmrMetrics): string {
  return `ids=${metrics.ids.join(" > ")}; categories=${metrics.categories.join(",") || "none"}; queryCosines=${metrics.queryCosines.map((score) => score.toFixed(6)).join(",") || "n/a"}; avgQuery=${fmt(metrics.averageQueryCosine)}; avgPairwise=${fmt(metrics.averagePairwiseCosine)}; distinct=${metrics.distinctCategoryCount}; relevantCoverage=${metrics.relevantTopicCoverage.covered}/3; unrelated=${metrics.unrelatedTopicSelected}`;
}

async function main(): Promise<void> {
  const result = await runMmrExperiment();
  assert.deepEqual(result.mmrBaseline.ids, ["grid-template-columns", "responsive-breakpoints", "grid-gap"]);
  assert.equal(result.edges.failure.caughtSameError, true);
  console.log("Offline MemoryVectorStore MMR experiment (synthetic vectors)");
  console.log(`Question: ${MMR_QUESTION}; query vector: ${JSON.stringify(MMR_QUERY_VECTOR)}`);
  console.log(`Similarity K=3: ${fmtMetrics(result.similarity.metrics)}; calls=${JSON.stringify(result.similarity.calls)}; reference scores=${result.similarity.scores.map(({ id, score }) => `${id}=${score.toFixed(9)}`).join(", ")}`);
  console.log(`MMR K=3 fetchK=8 lambda=0.5: ${fmtMetrics(result.mmrBaseline.metrics)}; calls=${JSON.stringify(result.mmrBaseline.calls)}; independent reference agrees=${result.referenceAgreement.mmrIds.join(",") === result.referenceAgreement.mmrReferenceIds.join(",")}`);
  console.log("Independent reference selection trace (not LangChain-returned scores):");
  console.log(`  Candidate pool by query cosine: ${result.mmrBaseline.reference.candidatePool.map((item) => `${item.id}=${item.queryCosine.toFixed(6)}`).join(", ")}`);
  console.log(`  First selected: ${result.mmrBaseline.reference.selected[0]?.id}`);
  for (const round of result.mmrBaseline.reference.trace) {
    console.log(`  Round ${round.round}: ${round.candidates.map((item) => `${item.id}(q=${item.queryCosine.toFixed(6)}, maxRedundancy=${item.maxRedundancy.toFixed(6)}, objective=${item.objective.toFixed(6)})`).join("; ")}; winner=${round.winnerId}`);
  }
  console.log("Lambda comparison:");
  for (const lambda of ["0", "0.25", "0.5", "0.75", "1"]) {
    const value = result.lambdaResults[lambda]!;
    console.log(`  lambda=${lambda}: ${fmtMetrics(value.metrics)}; calls=${JSON.stringify(value.calls)}`);
  }
  console.log("Candidate pool comparison:");
  for (const [fetchK, value] of Object.entries(result.fetchResults)) console.log(`  fetchK=${fetchK}: ${fmtMetrics(value.metrics)}; calls=${JSON.stringify(value.calls)}`);
  console.log(`Filtered MMR: ${fmtMetrics(result.filtering.metrics)}; reference=${result.referenceAgreement.filtered.reference.join(",")}; calls=${JSON.stringify(result.filtering.calls)}`);
  console.log(`Edges: ${JSON.stringify(result.edges, (_key, value) => value instanceof Error ? "[Error omitted]" : value)}`);
  console.log(`Operation calls=${JSON.stringify(result.operations)}; cumulative primary-store calls=${JSON.stringify(result.cumulativeCalls)}; stored records=${result.repeated.storedCount}`);
  console.log("Average pairwise cosine is a set-level evaluation metric; greedy MMR instead penalizes each candidate by its maximum cosine to already selected records.");
  console.log("Synthetic vectors demonstrate mechanics only and do not establish semantic retrieval quality or make MMR universally preferable.");
}

const invokedPath = process.argv[1] ? path.resolve(process.argv[1]) : "";
if (invokedPath === fileURLToPath(import.meta.url)) main().catch(() => { console.error("MMR experiment failed; fixture content and vectors were omitted."); process.exitCode = 1; });
