import assert from "node:assert/strict";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Document } from "@langchain/core/documents";
import type { EmbeddingsInterface } from "@langchain/core/embeddings";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { rankDocumentsByCosineSimilarity } from "../similarity.js";

const RECORDS = [
  { id: "grid-layout", category: "layout", content: "Grid layout arranges items in rows and columns. A grid container defines tracks so content can align across two dimensions.", vector: [0.8, 0.2, 0.1] },
  { id: "flexbox-layout", category: "layout", content: "Flexbox arranges items along one main axis. A flex container can align and distribute items in a row or a column.", vector: [0.7, 0.3, 0.2] },
  { id: "typography", category: "typography", content: "Typography describes the appearance of text, including its font family, size, weight, line height, and alignment.", vector: [0.1, 0.2, 0.9] },
] as const;

export const QUERY_VECTORS = {
  "Grid-related": [0.9, 0.2, 0.1],
  "Flexbox-related": [0.7, 0.4, 0.2],
  "Typography-related": [0.1, 0.2, 0.8],
  Unrelated: [-0.5, -0.5, -0.5],
} as const;

export type QueryName = keyof typeof QUERY_VECTORS;
export interface SearchProvider extends EmbeddingsInterface<number[]> {
  embedDocumentsCalls: number;
  embedQueryCalls: number;
  documentTextsProcessed: number;
  queryInputs: string[];
}

export function createSearchDocuments(): Document[] {
  return RECORDS.map((record) => new Document({
    pageContent: record.content,
    metadata: { recordKey: record.id, category: record.category, source: `synthetic/${record.id}.md` },
  }));
}

export function createSearchProvider(): SearchProvider {
  const documentVectors = new Map<string, readonly number[]>(RECORDS.map((record) => [record.content, record.vector]));
  const queryVectors = new Map<string, readonly number[]>(Object.entries(QUERY_VECTORS));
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
        if (!vector) throw new Error("Unknown synthetic document input.");
        return [...vector];
      });
    },
    async embedQuery(text) {
      this.embedQueryCalls += 1;
      this.queryInputs.push(text);
      const vector = queryVectors.get(text);
      if (!vector) throw new Error("Unknown synthetic query input.");
      return [...vector];
    },
  };
}

export async function createSearchScenario(order: readonly number[] = [0, 1, 2]) {
  const documents = createSearchDocuments();
  const provider = createSearchProvider();
  const store = new MemoryVectorStore(provider);
  await store.addVectors(order.map((index) => [...RECORDS[index]!.vector]), order.map((index) => documents[index]!));
  return { documents, provider, store };
}

export async function runVectorSearchExperiment() {
  const scenario = await createSearchScenario();
  const { store, provider } = scenario;
  const queryName: QueryName = "Grid-related";
  const query = QUERY_VECTORS[queryName];
  const before = { query: provider.embedQueryCalls, documents: provider.embedDocumentsCalls };
  const textResults = await store.similaritySearch(queryName, 3);
  const textCalls = { query: provider.embedQueryCalls - before.query, documents: provider.embedDocumentsCalls - before.documents };
  const scoredBefore = { query: provider.embedQueryCalls, documents: provider.embedDocumentsCalls };
  const scoredResults = await store.similaritySearchWithScore(queryName, 3);
  const scoredCalls = { query: provider.embedQueryCalls - scoredBefore.query, documents: provider.embedDocumentsCalls - scoredBefore.documents };
  const vectorBefore = { query: provider.embedQueryCalls, documents: provider.embedDocumentsCalls };
  const vectorResults = await store.similaritySearchVectorWithScore([...query], 3);
  const vectorCalls = { query: provider.embedQueryCalls - vectorBefore.query, documents: provider.embedDocumentsCalls - vectorBefore.documents };
  const equivalent = (left: readonly Document[], right: readonly Document[]) => left.map((doc) => doc.metadata.recordKey).join(",") === right.map((doc) => doc.metadata.recordKey).join(",");
  assert.ok(equivalent(textResults, scoredResults.map(([doc]) => doc)) && equivalent(textResults, vectorResults.map(([doc]) => doc)));

  const rankings = await Promise.all(Object.entries(QUERY_VECTORS).map(async ([name, vector]) => {
    const manual = rankDocumentsByCosineSimilarity(RECORDS.map((record) => record.content), RECORDS.map((record) => record.vector), vector, 3);
    const langchain = await store.similaritySearchVectorWithScore([...vector], 3);
    const byId = new Map<string, string>(RECORDS.map((record) => [record.content, record.id]));
    const actual = langchain.map(([doc, score]) => ({ id: doc.metadata.recordKey as string, score }));
    const expected = manual.map((result) => ({ id: byId.get(result.text)!, score: result.cosineSimilarity }));
    const maxDifference = Math.max(...actual.map((result) => Math.abs(result.score - expected.find((item) => item.id === result.id)!.score)));
    return { name, expected, actual, maxDifference, rankingAgreement: actual.map((item) => item.id).join(",") === expected.map((item) => item.id).join(",") };
  }));

  const topK: Record<string, string[]> = {};
  for (const k of [1, 2, 3, 5]) topK[String(k)] = (await store.similaritySearchVectorWithScore([...query], k)).map(([doc]) => doc.metadata.recordKey as string);
  const defaultTextCount = (await store.similaritySearch(queryName)).length;
  const defaultScoredCount = (await store.similaritySearchWithScore(queryName)).length;
  const invalidK: Record<string, { count: number; ids: string[] }> = {};
  for (const [label, k] of [["0", 0], ["-1", -1], ["1.5", 1.5], ["NaN", Number.NaN], ["Infinity", Number.POSITIVE_INFINITY]] as const) {
    const results = await store.similaritySearchVectorWithScore([...query], k);
    invalidK[label] = { count: results.length, ids: results.map(([doc]) => doc.metadata.recordKey as string) };
  }

  const empty = await createSearchScenario([]);
  const emptyText = await empty.store.similaritySearch(queryName, 3);
  const emptyScored = await empty.store.similaritySearchWithScore(queryName, 3);
  const emptyVector = await empty.store.similaritySearchVectorWithScore([...query], 3);

  const filterResults: Record<string, string[]> = {};
  for (const [name, category] of [["layout", "layout"], ["typography", "typography"], ["missing", "missing"]] as const) {
    filterResults[name] = (await store.similaritySearchWithScore(queryName, 5, (doc) => doc.metadata.category === category)).map(([doc]) => doc.metadata.recordKey as string);
  }
  const excludedTop = await store.similaritySearchWithScore(queryName, 2, (doc) => doc.metadata.recordKey !== "grid-layout");
  const excludeTopResult = excludedTop.map(([doc]) => doc.metadata.recordKey as string);

  const unrelated = await store.similaritySearchVectorWithScore([...QUERY_VECTORS.Unrelated], 3);
  const comparatorOrders = [];
  for (const order of [[0, 1, 2], [2, 1, 0]] as const) {
    const reversed = await createSearchScenario(order);
    comparatorOrders.push((await reversed.store.similaritySearchVectorWithScore([...query], 3)).map(([doc]) => doc.metadata.recordKey as string));
  }

  const tiedDocs = createSearchDocuments();
  const tieProvider = createSearchProvider();
  const tiedStore = new MemoryVectorStore(tieProvider);
  const identical = tiedDocs.map(() => [1, 0, 0]);
  await tiedStore.addVectors(identical, tiedDocs);
  const tiedFull = await tiedStore.similaritySearchVectorWithScore([1, 0, 0], 3);
  const tiedTopOne = await tiedStore.similaritySearchVectorWithScore([1, 0, 0], 1);
  const boundaryStore = new MemoryVectorStore(createSearchProvider());
  await boundaryStore.addVectors([[1, 0, 0], [0, 1, 0], [0, 1, 0]], tiedDocs);
  const boundaryTie = await boundaryStore.similaritySearchVectorWithScore([1, 0, 0], 2);

  return {
    scenario, queryName, textResults, scoredResults, vectorResults, textCalls, scoredCalls, vectorCalls,
    cumulativeCalls: { query: provider.embedQueryCalls, documents: provider.embedDocumentsCalls }, rankings,
    topK, defaultTextCount, defaultScoredCount, invalidK,
    empty: { text: emptyText.length, scored: emptyScored.length, vector: emptyVector.length, queryCalls: empty.provider.embedQueryCalls },
    filterResults, excludedTop: excludeTopResult, unrelated: unrelated.map(([doc, score]) => ({ id: doc.metadata.recordKey as string, score })),
    comparatorOrders,
    ties: {
      full: tiedFull.map(([doc, score]) => ({ id: doc.metadata.recordKey as string, score })),
      topOne: tiedTopOne.map(([doc, score]) => ({ id: doc.metadata.recordKey as string, score })),
      boundary: boundaryTie.map(([doc, score]) => ({ id: doc.metadata.recordKey as string, score })),
      expectedIds: tiedDocs.map((doc) => doc.metadata.recordKey as string),
    },
  };
}

async function main(): Promise<void> {
  const result = await runVectorSearchExperiment();
  console.log("Offline MemoryVectorStore similarity search (synthetic vectors)");
  console.log(`Methods: ${result.textResults.map((doc) => doc.metadata.recordKey).join(" > ")}; query calls per operation text=${result.textCalls.query}, scored=${result.scoredCalls.query}, vector=${result.vectorCalls.query}; cumulative=${result.cumulativeCalls.query}`);
  console.log(`Top-K counts: ${Object.entries(result.topK).map(([k, ids]) => `${k}:${ids.length}`).join(", ")}; default text/scored=${result.defaultTextCount}/${result.defaultScoredCount}`);
  console.log(`Observed invalid K counts: ${JSON.stringify(Object.fromEntries(Object.entries(result.invalidK).map(([k, value]) => [k, value.count])))}`);
  console.log(`Empty store counts text/scored/vector=${result.empty.text}/${result.empty.scored}/${result.empty.vector}; text query embeddings=${result.empty.queryCalls}`);
  console.log("Manual cosine versus MemoryVectorStore:");
  for (const ranking of result.rankings) console.log(`  ${ranking.name}: manual ${ranking.expected.map((item) => `${item.id}=${item.score.toFixed(12)}`).join(", ")}; store ${ranking.actual.map((item) => `${item.id}=${item.score.toFixed(12)}`).join(", ")}; max |Δ|=${ranking.maxDifference}; ranking agreement=${ranking.rankingAgreement}`);
  console.log(`Filters: ${JSON.stringify(result.filterResults)}; excluding top result => ${result.excludedTop.join(", ")}`);
  console.log(`Unrelated query: ${result.unrelated.map((item) => `${item.id}=${item.score.toFixed(12)}`).join(", ")}`);
  console.log(`Tie fixture (order unspecified): ${JSON.stringify(result.ties)}; insertion-order rankings=${JSON.stringify(result.comparatorOrders)}`);
  console.log("No external calls; vectors are synthetic fixtures, not semantic embeddings or retrieval-quality evidence.");
}

const invokedPath = process.argv[1] ? path.resolve(process.argv[1]) : "";
if (invokedPath === fileURLToPath(import.meta.url)) main().catch(() => { console.error("Vector search experiment failed; fixture content and vectors were omitted."); process.exitCode = 1; });
