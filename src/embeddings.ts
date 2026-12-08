import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import type { GoogleGenerativeAIEmbeddingsParams } from "@langchain/google-genai";
import { TaskType } from "@google/generative-ai";

export type EmbeddingTask = typeof TaskType.RETRIEVAL_DOCUMENT | typeof TaskType.RETRIEVAL_QUERY;

export const EMBEDDING_MODEL = "gemini-embedding-001";
export const EMBEDDING_DIMENSIONS = 3072;

export function requireGoogleApiKey(apiKey: string | undefined): string {
  if (!apiKey) {
    throw new Error("GOOGLE_API_KEY is not configured. Add it to your local .env file.");
  }

  return apiKey;
}

export function createGoogleEmbeddings(taskType: EmbeddingTask): GoogleGenerativeAIEmbeddings {
  const apiKey = requireGoogleApiKey(process.env.GOOGLE_API_KEY);

  const configuration: GoogleGenerativeAIEmbeddingsParams = {
    apiKey,
    modelName: EMBEDDING_MODEL,
    outputDimensionality: EMBEDDING_DIMENSIONS,
    taskType,
  };

  return new GoogleGenerativeAIEmbeddings(configuration);
}

export function validateEmbeddingVectors(
  vectors: readonly (readonly number[])[],
  expectedCount: number,
): number {
  if (!Number.isInteger(expectedCount) || expectedCount < 0) {
    throw new Error("Expected vector count must be a non-negative integer.");
  }

  if (vectors.length !== expectedCount) {
    throw new Error(`Expected ${expectedCount} vectors but received ${vectors.length}.`);
  }

  if (vectors.length === 0) {
    return 0;
  }

  const dimensions = vectors[0]?.length ?? 0;
  if (dimensions === 0) {
    throw new Error("Embedding vectors must contain at least one value.");
  }

  for (const vector of vectors) {
    if (vector.length !== dimensions) {
      throw new Error("Embedding vectors have inconsistent dimensions.");
    }

    if (!vector.every(Number.isFinite)) {
      throw new Error("Embedding vectors must contain only finite numbers.");
    }
  }

  return dimensions;
}

export function calculateVectorMagnitude(vector: readonly number[]): number {
  if (vector.length === 0 || !vector.every(Number.isFinite)) {
    throw new Error("Vector magnitude requires a non-empty vector of finite numbers.");
  }

  return Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
}

export { TaskType };
