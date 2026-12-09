import type { VectorStoreRetriever } from "@langchain/core/vectorstores";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";

export type SimilarityRetrieverConfig = {
  searchType?: "similarity";
  k?: number;
  filter?: MemoryVectorStore["FilterType"];
  fetchK?: never;
  lambda?: never;
};

export type MmrRetrieverConfig = {
  searchType: "mmr";
  k?: number;
  fetchK?: number;
  lambda?: number;
  filter?: MemoryVectorStore["FilterType"];
};

export type RetrieverConfig = SimilarityRetrieverConfig | MmrRetrieverConfig;

type ResolvedRetrieverConfig =
  | { searchType: "similarity"; k: number; filter?: MemoryVectorStore["FilterType"] }
  | { searchType: "mmr"; k: number; fetchK: number; lambda: number; filter?: MemoryVectorStore["FilterType"] };

export class RetrieverConfigurationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "RetrieverConfigurationError";
  }
}

const ALLOWED_KEYS = new Set(["searchType", "k", "filter", "fetchK", "lambda"]);

function isPlainConfiguration(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  try {
    const prototype = Object.getPrototypeOf(value);
    return prototype === Object.prototype || prototype === null;
  } catch {
    return false;
  }
}

function isMetadataFilter(value: unknown): value is MemoryVectorStore["FilterType"] {
  return typeof value === "function";
}

function resolveConfiguration(config?: RetrieverConfig): ResolvedRetrieverConfig {
  let values: Record<string, unknown> = {};
  if (config !== undefined) {
    if (!isPlainConfiguration(config)) {
      throw new RetrieverConfigurationError("Configuration must be a plain object.");
    }
    values = config;
  }

  for (const key of Reflect.ownKeys(values)) {
    if (typeof key !== "string" || !ALLOWED_KEYS.has(key)) {
      throw new RetrieverConfigurationError(`Unknown configuration property: ${String(key)}.`);
    }
  }

  const rawSearchType = values.searchType;
  if (rawSearchType !== undefined && rawSearchType !== "similarity" && rawSearchType !== "mmr") {
    throw new RetrieverConfigurationError('searchType must be "similarity" or "mmr".');
  }
  const searchType = rawSearchType ?? "similarity";

  const k = values.k === undefined ? 4 : values.k;
  if (typeof k !== "number" || !Number.isSafeInteger(k) || k <= 0) {
    throw new RetrieverConfigurationError("k must be a positive safe integer.");
  }

  let filter: MemoryVectorStore["FilterType"] | undefined;
  if (values.filter !== undefined) {
    if (!isMetadataFilter(values.filter)) {
      throw new RetrieverConfigurationError("filter must be a function when supplied.");
    }
    filter = values.filter;
  }

  if (searchType === "similarity") {
    if (values.fetchK !== undefined || values.lambda !== undefined) {
      throw new RetrieverConfigurationError('fetchK and lambda are only supported when searchType is "mmr".');
    }
    return { searchType, k, ...(filter === undefined ? {} : { filter }) };
  }

  const fetchK = values.fetchK === undefined ? Math.max(20, k) : values.fetchK;
  if (typeof fetchK !== "number" || !Number.isSafeInteger(fetchK) || fetchK <= 0) {
    throw new RetrieverConfigurationError("fetchK must be a positive safe integer.");
  }
  if (fetchK < k) {
    throw new RetrieverConfigurationError("fetchK must be greater than or equal to k.");
  }

  const lambda = values.lambda === undefined ? 0.5 : values.lambda;
  if (typeof lambda !== "number" || !Number.isFinite(lambda) || lambda < 0 || lambda > 1) {
    throw new RetrieverConfigurationError("lambda must be a finite number between 0 and 1 inclusive.");
  }

  return { searchType, k, fetchK, lambda, ...(filter === undefined ? {} : { filter }) };
}

/** Creates a validated native LangChain retriever over an already initialized store. */
export function createRetriever(
  store: MemoryVectorStore,
  config?: RetrieverConfig,
): VectorStoreRetriever<MemoryVectorStore> {
  const resolved = resolveConfiguration(config);
  if (resolved.searchType === "similarity") {
    return store.asRetriever({
      searchType: "similarity",
      k: resolved.k,
      ...(resolved.filter === undefined ? {} : { filter: resolved.filter }),
    });
  }

  return store.asRetriever({
    searchType: "mmr",
    k: resolved.k,
    ...(resolved.filter === undefined ? {} : { filter: resolved.filter }),
    searchKwargs: { fetchK: resolved.fetchK, lambda: resolved.lambda },
  });
}
