import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import type { GoogleGenerativeAIEmbeddingsParams } from "@langchain/google-genai";
import type { EmbeddingProvider } from "./document-embedding-service.js";
import { TaskType } from "@google/generative-ai";
export { calculateVectorMagnitude, validateEmbeddingVectors } from "./vector-utils.js";

type Assert<T extends true> = T;
type GoogleDocumentEmbeddingClientIsCompatible = Assert<
  GoogleGenerativeAIEmbeddings extends EmbeddingProvider ? true : false
>;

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

export { TaskType };
