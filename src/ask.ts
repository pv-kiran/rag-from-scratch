import assert from "node:assert/strict";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { EmbeddingsInterface } from "@langchain/core/embeddings";
import { createRetriever } from "./retrieval-service.js";
import { initializeKnowledgeBase } from "./knowledge-base.js";
import { createGoogleEmbeddings, EMBEDDING_DIMENSIONS, requireGoogleApiKey, TaskType } from "./embeddings.js";
import { ChatModelConfigurationError, createChatModel } from "./chat-model.js";
import { createRagService, createStructuredAnswerRunnable, MAX_QUESTION_CHARS } from "./rag-service.js";
import { runAskCli } from "./ask-cli.js";
import { preflightSyntheticFixtureDirectory } from "./experiments/synthetic-fixture-safety.js";
import { createGuardedDocumentProvider } from "./experiments/knowledge-base-experiment-support.js";
import { assertDatasetTransmissionAllowed, resolveAskConfig } from "./ask-config.js";
import { tailwindSourceUrl } from "./tailwind-source-urls.js";

const FIXTURE_DIRECTORY = fileURLToPath(new URL("../tests/fixtures/synthetic-layout-docs/", import.meta.url));
const DOCUMENT_BATCH_SIZE = 5;
export const ASK_MAX_OUTPUT_TOKENS = 4_096;

export function resolveAskMaxOutputTokens(value = process.env.ASK_MAX_OUTPUT_TOKENS): number {
  if (value === undefined) return ASK_MAX_OUTPUT_TOKENS;
  if (!/^\d+$/.test(value)) throw new ChatModelConfigurationError("ASK_MAX_OUTPUT_TOKENS must be a positive integer.");
  const parsed = Number(value);
  if (!Number.isSafeInteger(parsed) || parsed < 1 || parsed > 65_536) {
    throw new ChatModelConfigurationError("ASK_MAX_OUTPUT_TOKENS must be between 1 and 65536.");
  }
  return parsed;
}

function createInteractiveQueryProvider(provider: Pick<EmbeddingsInterface<number[]>, "embedQuery">): EmbeddingsInterface<number[]> & { getLastQueryVector(): readonly number[] | undefined } {
  let lastQueryVector: readonly number[] | undefined;
  return {
    getLastQueryVector: () => lastQueryVector,
    async embedDocuments() {
      throw new Error("The query provider cannot embed documents.");
    },
    async embedQuery(question) {
      if (typeof question !== "string" || question.trim().length === 0 || question.length > MAX_QUESTION_CHARS) {
        throw new Error("The question is empty or exceeds the interactive input limit.");
      }
      const vector = await provider.embedQuery(question);
      lastQueryVector = [...vector];
      return vector;
    },
  };
}

export async function initializeAskService(
  writeProgress: (message: string) => void = () => {},
  config = resolveAskConfig(),
): Promise<ReturnType<typeof createRagService>> {
  assertDatasetTransmissionAllowed(config);
  const prepared = await preflightSyntheticFixtureDirectory(FIXTURE_DIRECTORY);
  assert.equal(prepared.files.length, 4);
  assert.equal(prepared.chunks.length, 12);
  const expectedTexts = prepared.chunks.map((chunk) => chunk.pageContent);
  const batchSizes = Array.from({ length: Math.ceil(expectedTexts.length / DOCUMENT_BATCH_SIZE) }, (_, index) =>
    Math.min(DOCUMENT_BATCH_SIZE, expectedTexts.length - index * DOCUMENT_BATCH_SIZE),
  );

  requireGoogleApiKey(process.env.GOOGLE_API_KEY);
  const documentClient = createGoogleEmbeddings(TaskType.RETRIEVAL_DOCUMENT);
  const queryClient = createGoogleEmbeddings(TaskType.RETRIEVAL_QUERY);
  const trackedQueryProvider = createInteractiveQueryProvider(queryClient);
  const model = createChatModel({ maxOutputTokens: config.maxOutputTokens });
  const answerRunnable = createStructuredAnswerRunnable(model);
  const guardedDocumentProvider = createGuardedDocumentProvider(
    expectedTexts,
    batchSizes,
    documentClient,
    async () => {
      const current = await preflightSyntheticFixtureDirectory(FIXTURE_DIRECTORY);
      if (current.chunks.length !== expectedTexts.length || current.chunks.some((chunk, index) => chunk.pageContent !== expectedTexts[index])) {
        throw new Error("The approved synthetic dataset changed during initialization.");
      }
    },
  );

  writeProgress(`Embedding the 12 approved chunks in ${batchSizes.length} small batches...`);
  const initialized = await initializeKnowledgeBase(FIXTURE_DIRECTORY, {
    documentEmbeddingProvider: guardedDocumentProvider,
    queryEmbeddingProvider: trackedQueryProvider,
    expectedDimensions: EMBEDDING_DIMENSIONS,
    batchSize: DOCUMENT_BATCH_SIZE,
  });
  writeProgress("Synthetic documentation embeddings are ready.");
  guardedDocumentProvider.assertComplete();
  if (initialized.stats.loadedFileCount !== 4 || initialized.stats.finalChunkCount !== 12 || initialized.store.memoryVectors.length !== 12) {
    throw new Error("The initialized knowledge base did not match the approved synthetic fixture baseline.");
  }

  const retriever = createRetriever(initialized.store, { searchType: "similarity", k: config.topK });
  return createRagService({
    retriever,
    generate: (input) => answerRunnable.invoke(input),
    maxContextChars: config.maxContextChars,
    debug: config.debug,
    resolveSourceUrl: (source) => tailwindSourceUrl(source.source),
    ...(config.debug ? {
      similarityScores: (documents) => {
        const queryVector = trackedQueryProvider.getLastQueryVector();
        if (queryVector === undefined) return documents.map(() => undefined);
        return documents.map((document) => {
          const match = initialized.store.memoryVectors.find((record) =>
            record.content === document.pageContent &&
            record.metadata.source === document.metadata.source &&
            record.metadata.chunkIndex === document.metadata.chunkIndex &&
            record.metadata.partIndex === document.metadata.partIndex,
          );
          return match === undefined ? undefined : initialized.store.similarity([...queryVector], match.embedding);
        });
      },
    } : {}),
  });
}

async function main(): Promise<void> {
  const config = resolveAskConfig();
  const started = await runAskCli({
    input: process.stdin,
    output: process.stdout,
    datasetLabel: config.datasetLabel,
    debug: config.debug,
    initialize: () => initializeAskService((message) => process.stdout.write(`${message}\n`), config),
  });
  if (!started) process.exitCode = 1;
}

const invokedPath = process.argv[1] ? path.resolve(process.argv[1]) : "";
if (invokedPath === fileURLToPath(import.meta.url)) {
  void main().catch(() => {
    console.error("Ask the Docs could not start because a configuration or initialization error occurred. Details were suppressed.");
    process.exitCode = 1;
  });
}
