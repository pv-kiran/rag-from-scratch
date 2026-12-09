import type { Document } from "@langchain/core/documents";
import {
  calculateVectorMagnitude,
  validateEmbeddingVectors,
} from "./vector-utils.js";

export interface EmbeddingProvider {
  embedDocuments(texts: string[]): Promise<number[][]>;
}

export interface EmbeddingProgress {
  completedDocuments: number;
  totalDocuments: number;
  completedBatches: number;
  totalBatches: number;
}

export interface DocumentEmbeddingOptions {
  expectedDimensions: number;
  batchSize?: number;
  onProgress?: (progress: Readonly<EmbeddingProgress>) => void | Promise<void>;
}

export interface EmbeddedDocument {
  document: Document;
  embedding: number[];
}

export type DocumentEmbeddingErrorCategory =
  | "invalid-input"
  | "provider-failure"
  | "invalid-provider-response"
  | "progress-callback-failure";

export class DocumentEmbeddingServiceError extends Error {
  constructor(
    message: string,
    readonly category: DocumentEmbeddingErrorCategory,
    readonly completedDocuments: number,
    readonly batchNumber?: number,
    readonly httpStatus?: number,
  ) {
    super(message);
    this.name = "DocumentEmbeddingServiceError";
  }
}

function safeHttpStatus(error: unknown): number | undefined {
  if ((typeof error !== "object" && typeof error !== "function") || error === null) return undefined;
  try {
    const descriptor = Object.getOwnPropertyDescriptor(error, "status");
    const status = descriptor && "value" in descriptor ? descriptor.value : undefined;
    return typeof status === "number" && Number.isInteger(status) && status >= 100 && status <= 599
      ? status
      : undefined;
  } catch {
    return undefined;
  }
}

function invalidInput(message: string): DocumentEmbeddingServiceError {
  return new DocumentEmbeddingServiceError(message, "invalid-input", 0);
}

function invalidProviderResponse(
  batchNumber: number,
  totalBatches: number,
  completedDocuments: number,
  reason: string,
): DocumentEmbeddingServiceError {
  return new DocumentEmbeddingServiceError(
    `Invalid provider response in batch ${batchNumber}/${totalBatches} after ${completedDocuments} completed documents: ${reason}.`,
    "invalid-provider-response",
    completedDocuments,
    batchNumber,
  );
}

function validateOptions(
  provider: EmbeddingProvider,
  options: DocumentEmbeddingOptions,
): { batchSize: number; expectedDimensions: number; onProgress?: DocumentEmbeddingOptions["onProgress"] } {
  const batchSize = options.batchSize ?? 20;

  if (!Number.isInteger(batchSize) || batchSize <= 0) {
    throw invalidInput("Batch size must be a positive integer.");
  }
  if (!Number.isInteger(options.expectedDimensions) || options.expectedDimensions <= 0) {
    throw invalidInput("Expected vector dimensions must be a positive integer.");
  }
  if (options.onProgress !== undefined && typeof options.onProgress !== "function") {
    throw invalidInput("Progress callback must be a function when provided.");
  }
  if (!provider || typeof provider.embedDocuments !== "function") {
    throw invalidInput("Embedding provider must implement embedDocuments().");
  }

  return {
    batchSize,
    expectedDimensions: options.expectedDimensions,
    onProgress: options.onProgress,
  };
}

function validateDocuments(documents: readonly Document[]): void {
  if (!Array.isArray(documents)) {
    throw invalidInput("Documents must be provided as an array.");
  }

  for (const [index, document] of documents.entries()) {
    if (!document || typeof document.pageContent !== "string" || document.pageContent.trim().length === 0) {
      throw invalidInput(`Document at index ${index} must contain non-whitespace text.`);
    }
  }
}

function validateBatchVectors(
  vectors: unknown,
  expectedCount: number,
  expectedDimensions: number,
  batchNumber: number,
  totalBatches: number,
  completedDocuments: number,
): asserts vectors is number[][] {
  if (!Array.isArray(vectors)) {
    throw invalidProviderResponse(batchNumber, totalBatches, completedDocuments, "expected a vector array");
  }
  if (vectors.length !== expectedCount) {
    throw invalidProviderResponse(batchNumber, totalBatches, completedDocuments, "vector count did not match the batch size");
  }

  let dimensions: number;
  try {
    dimensions = validateEmbeddingVectors(vectors, expectedCount);
  } catch {
    throw invalidProviderResponse(
      batchNumber,
      totalBatches,
      completedDocuments,
      "vectors failed dimension, finite-value, or non-empty validation",
    );
  }

  if (dimensions !== expectedDimensions) {
    throw invalidProviderResponse(
      batchNumber,
      totalBatches,
      completedDocuments,
      "vector dimensions did not match the configured size",
    );
  }

  for (const vector of vectors) {
    let magnitude: number;
    try {
      magnitude = calculateVectorMagnitude(vector);
    } catch {
      throw invalidProviderResponse(
        batchNumber,
        totalBatches,
        completedDocuments,
        "vector magnitude could not be validated",
      );
    }
    if (magnitude === 0) {
      throw invalidProviderResponse(
        batchNumber,
        totalBatches,
        completedDocuments,
        "zero-magnitude vectors are not valid document embeddings",
      );
    }
  }
}

export async function embedDocumentsInBatches(
  documents: readonly Document[],
  provider: EmbeddingProvider,
  options: DocumentEmbeddingOptions,
): Promise<EmbeddedDocument[]> {
  const { batchSize, expectedDimensions, onProgress } = validateOptions(provider, options);
  validateDocuments(documents);

  const totalBatches = Math.ceil(documents.length / batchSize);
  const embeddedDocuments: EmbeddedDocument[] = [];
  let completedDocuments = 0;

  for (let start = 0; start < documents.length; start += batchSize) {
    const batchDocuments = documents.slice(start, start + batchSize);
    const batchNumber = Math.floor(start / batchSize) + 1;
    let vectors: number[][];

    try {
      vectors = await provider.embedDocuments(batchDocuments.map((document) => document.pageContent));
    } catch (error) {
      throw new DocumentEmbeddingServiceError(
        `Embedding provider failed for batch ${batchNumber}/${totalBatches} after ${completedDocuments} completed documents; provider details suppressed.`,
        "provider-failure",
        completedDocuments,
        batchNumber,
        safeHttpStatus(error),
      );
    }

    validateBatchVectors(
      vectors,
      batchDocuments.length,
      expectedDimensions,
      batchNumber,
      totalBatches,
      completedDocuments,
    );

    const batchResults = batchDocuments.map((document, index): EmbeddedDocument => ({
      document,
      embedding: vectors[index]!,
    }));
    embeddedDocuments.push(...batchResults);
    completedDocuments += batchDocuments.length;

    if (onProgress) {
      const progress = Object.freeze({
        completedDocuments,
        totalDocuments: documents.length,
        completedBatches: batchNumber,
        totalBatches,
      });
      try {
        await onProgress(progress);
      } catch {
        throw new DocumentEmbeddingServiceError(
          `Progress callback failed after batch ${batchNumber}/${totalBatches}; ${completedDocuments} documents were validated. Callback details suppressed.`,
          "progress-callback-failure",
          completedDocuments,
          batchNumber,
        );
      }
    }
  }

  return embeddedDocuments;
}
