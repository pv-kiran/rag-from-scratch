import assert from "node:assert/strict";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createSearchScenario, QUERY_VECTORS } from "./vector-search-experiment.js";

export const RETRIEVER_QUESTION = "Which synthetic example describes arranging items in rows and columns?";
export const RETRIEVER_UNRELATED_QUESTION = "What is the capital of Japan?";

function installQuestionMapping(provider: Awaited<ReturnType<typeof createSearchScenario>>["provider"]) {
  const original = provider.embedQuery.bind(provider);
  provider.embedQuery = async (text: string) => {
    if (text === RETRIEVER_QUESTION) {
      provider.embedQueryCalls += 1;
      provider.queryInputs.push(text);
      return [...QUERY_VECTORS["Grid-related"]];
    }
    if (text === RETRIEVER_UNRELATED_QUESTION) {
      provider.embedQueryCalls += 1;
      provider.queryInputs.push(text);
      return [...QUERY_VECTORS.Unrelated];
    }
    return original(text);
  };
}

const callSnapshot = (provider: { embedDocumentsCalls: number; embedQueryCalls: number }) => ({
  documents: provider.embedDocumentsCalls,
  queries: provider.embedQueryCalls,
});
const callDelta = (after: ReturnType<typeof callSnapshot>, before: ReturnType<typeof callSnapshot>) => ({
  documents: after.documents - before.documents,
  queries: after.queries - before.queries,
});
const ids = (documents: readonly { metadata: Record<string, unknown> }[]) => documents.map((doc) => doc.metadata.recordKey as string);

export async function runRetrieverExperiment() {
  const scenario = await createSearchScenario();
  const { store, provider, documents } = scenario;
  installQuestionMapping(provider);
  const creationBefore = callSnapshot(provider);
  const retriever = store.asRetriever({ k: 3 });
  const defaultRetriever = store.asRetriever();
  const creationCalls = callDelta(callSnapshot(provider), creationBefore);
  assert.equal(defaultRetriever.k, 4, "installed VectorStoreRetriever default K");

  const invocationCalls = [] as ReturnType<typeof callDelta>[];
  const before = callSnapshot(provider);
  const retrieved = await retriever.invoke(RETRIEVER_QUESTION);
  invocationCalls.push(callDelta(callSnapshot(provider), before));
  const directBefore = callSnapshot(provider);
  const direct = await store.similaritySearch(RETRIEVER_QUESTION, 3);
  const directCalls = callDelta(callSnapshot(provider), directBefore);
  const scoredBefore = callSnapshot(provider);
  const scored = await store.similaritySearchWithScore(RETRIEVER_QUESTION, 3);
  const scoredCalls = callDelta(callSnapshot(provider), scoredBefore);

  const topK: Record<string, string[]> = {};
  for (const k of [1, 2, 3, 5]) {
    const operationBefore = callSnapshot(provider);
    topK[String(k)] = ids(await store.asRetriever({ k }).invoke(RETRIEVER_QUESTION));
    invocationCalls.push(callDelta(callSnapshot(provider), operationBefore));
  }
  const defaultBefore = callSnapshot(provider);
  const defaultResults = await defaultRetriever.invoke(RETRIEVER_QUESTION);
  const defaultCalls = callDelta(callSnapshot(provider), defaultBefore);

  const layout = store.asRetriever({ k: 5, filter: (doc) => doc.metadata.category === "layout" });
  const typography = store.asRetriever({ k: 5, filter: (doc) => doc.metadata.category === "typography" });
  const typographyK1 = store.asRetriever({ k: 1, filter: (doc) => doc.metadata.category === "typography" });
  const layoutBefore = callSnapshot(provider);
  const layoutResults = await layout.invoke(RETRIEVER_QUESTION);
  const layoutCalls = callDelta(callSnapshot(provider), layoutBefore);
  const typographyBefore = callSnapshot(provider);
  const typographyResults = await typography.invoke(RETRIEVER_QUESTION);
  const typographyCalls = callDelta(callSnapshot(provider), typographyBefore);
  const typographyK1Before = callSnapshot(provider);
  const typographyK1Results = await typographyK1.invoke(RETRIEVER_QUESTION);
  const typographyK1Calls = callDelta(callSnapshot(provider), typographyK1Before);

  const repeated = store.asRetriever({ k: 2 });
  const repeatBefore = callSnapshot(provider);
  const repeatedFirst = await repeated.invoke(RETRIEVER_QUESTION);
  const repeatedSecond = await repeated.invoke(RETRIEVER_QUESTION);
  const repeatedCalls = callDelta(callSnapshot(provider), repeatBefore);
  const secondRetrieverBefore = callSnapshot(provider);
  const secondRetriever = store.asRetriever({ k: 2 });
  const secondRetrieverResults = await secondRetriever.invoke(RETRIEVER_QUESTION);
  const secondRetrieverCalls = callDelta(callSnapshot(provider), secondRetrieverBefore);

  const unrelatedBefore = callSnapshot(provider);
  const unrelated = await store.asRetriever({ k: 3 }).invoke(RETRIEVER_UNRELATED_QUESTION);
  const unrelatedCalls = callDelta(callSnapshot(provider), unrelatedBefore);
  const empty = await createSearchScenario([]);
  installQuestionMapping(empty.provider);
  const emptyRetriever = empty.store.asRetriever({ k: 3 });
  const emptyCreationCalls = callDelta(callSnapshot(empty.provider), { documents: 0, queries: 0 });
  const emptyBefore = callSnapshot(empty.provider);
  const emptyResults = await emptyRetriever.invoke(RETRIEVER_QUESTION);
  const emptyInvocationCalls = callDelta(callSnapshot(empty.provider), emptyBefore);

  return {
    documents, provider, store, retriever, defaultRetriever, creationCalls,
    retrieved, direct, scored, invocationCalls, directCalls, scoredCalls,
    topK, defaultK: defaultRetriever.k, defaultIds: ids(defaultResults), defaultCalls,
    filters: {
      layout: ids(layoutResults), typography: ids(typographyResults), typographyK1: ids(typographyK1Results),
      layoutDocuments: layoutResults.map(({ pageContent, metadata }) => ({ pageContent, metadata })),
      typographyDocuments: typographyResults.map(({ pageContent, metadata }) => ({ pageContent, metadata })),
      typographyK1Documents: typographyK1Results.map(({ pageContent, metadata }) => ({ pageContent, metadata })),
      layoutCalls, typographyCalls, typographyK1Calls,
    },
    repeated: { first: ids(repeatedFirst), second: ids(repeatedSecond), calls: repeatedCalls, secondRetriever: ids(secondRetrieverResults), secondRetrieverCalls, storedCount: store.memoryVectors.length },
    unrelated: { ids: ids(unrelated), calls: unrelatedCalls },
    empty: { creationCalls: emptyCreationCalls, ids: ids(emptyResults), invocationCalls: emptyInvocationCalls },
    cumulativeCalls: callSnapshot(provider),
  };
}

export async function runRetrieverFailureExperiment() {
  const { store, provider } = await createSearchScenario();
  installQuestionMapping(provider);
  const expected = new Error("synthetic query provider failure");
  provider.embedQuery = async () => {
    provider.embedQueryCalls += 1;
    provider.queryInputs.push(RETRIEVER_QUESTION);
    throw expected;
  };
  const retriever = store.asRetriever({ k: 3 });
  let caught: unknown;
  try { await retriever.invoke(RETRIEVER_QUESTION); } catch (error) { caught = error; }
  return { caught, expected, calls: callSnapshot(provider) };
}

async function main(): Promise<void> {
  const result = await runRetrieverExperiment();
  const failure = await runRetrieverFailureExperiment();
  assert.equal(failure.caught, failure.expected);
  assert.equal(failure.calls.queries, 1);
  console.log("Offline LangChain Retriever experiment (synthetic vectors)");
  console.log(`Creation calls=${JSON.stringify(result.creationCalls)}; configured K=3; installed default K=${result.defaultK}`);
  console.log(`Retriever IDs=${ids(result.retrieved).join(" > ")}; direct IDs=${ids(result.direct).join(" > ")}; scored reference=${result.scored.map(([doc, score]) => `${doc.metadata.recordKey}=${score.toFixed(12)}`).join(", ")}`);
  console.log(`Top-K IDs=${JSON.stringify(result.topK)}; default result count=${result.defaultIds.length}`);
  console.log(`Filters: layout=${result.filters.layout.join(",")}; typography=${result.filters.typography.join(",")}; typography K=1=${result.filters.typographyK1.join(",")}; per-operation query calls=1/1/1; repeated=${JSON.stringify(result.repeated)}`);
  console.log(`Empty=${JSON.stringify(result.empty)}; unrelated IDs=${result.unrelated.ids.join(" > ")}; calls=${JSON.stringify(result.unrelated.calls)}`);
  console.log(`Per-operation query calls: invocation=${JSON.stringify(result.invocationCalls)}, direct=${JSON.stringify(result.directCalls)}, scored=${JSON.stringify(result.scoredCalls)}, default=${JSON.stringify(result.defaultCalls)}`);
  console.log(`Cumulative calls=${JSON.stringify(result.cumulativeCalls)}; failure propagated=${failure.caught === failure.expected}; failure query calls=${failure.calls.queries}`);
  console.log("All vectors and queries are deterministic synthetic fixtures; no semantic quality is established.");
}

const invokedPath = process.argv[1] ? path.resolve(process.argv[1]) : "";
if (invokedPath === fileURLToPath(import.meta.url)) main().catch(() => { console.error("Retriever experiment failed; synthetic document content and vectors were omitted."); process.exitCode = 1; });
