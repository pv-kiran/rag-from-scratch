import type { Document } from "@langchain/core/documents";
import type { EmbeddingsInterface } from "@langchain/core/embeddings";
import { MemoryVectorStore } from "@langchain/classic/vectorstores/memory";
import { loadMarkdownFiles } from "./document-loader.js";
import { toDocuments } from "./document-transformer.js";
import {
  embedDocumentsInBatches,
  type EmbeddingProvider,
} from "./document-embedding-service.js";
import type { RecursiveSplitterConfig } from "./recursive-splitter.js";
import { splitDocumentsByHeading } from "./document-splitter.js";
import { splitOversizedDocuments } from "./recursive-splitter.js";

export interface KnowledgeBaseOptions {
  documentEmbeddingProvider: EmbeddingProvider;
  queryEmbeddingProvider: EmbeddingsInterface<number[]>;
  expectedDimensions: number;
  batchSize?: number;
  splitterConfig?: Partial<RecursiveSplitterConfig>;
}

export interface KnowledgeBaseStats {
  loadedFileCount: number;
  sourceDocumentCount: number;
  headingSectionCount: number;
  finalChunkCount: number;
  embeddedDocumentCount: number;
  submittedVectorCount: number;
}

export interface InitializedKnowledgeBase {
  store: MemoryVectorStore;
  stats: KnowledgeBaseStats;
}

/** Builds a fresh in-memory knowledge base from Markdown and MDX files. */
export async function initializeKnowledgeBase(
  directory: string,
  options: KnowledgeBaseOptions,
): Promise<InitializedKnowledgeBase> {
  const files = await loadMarkdownFiles(directory);
  if (files.length === 0) {
    throw new Error("Knowledge base initialization requires at least one Markdown or MDX file.");
  }

  const documents = toDocuments(files);
  const headingSections = splitDocumentsByHeading(documents);
  const chunks = await splitOversizedDocuments(headingSections, options.splitterConfig);
  if (chunks.length === 0 || chunks.every((chunk) => chunk.pageContent.trim().length === 0)) {
    throw new Error("Knowledge base initialization produced no usable text chunks.");
  }

  const embeddedDocuments = await embedDocumentsInBatches(
    chunks,
    options.documentEmbeddingProvider,
    {
      expectedDimensions: options.expectedDimensions,
      ...(options.batchSize === undefined ? {} : { batchSize: options.batchSize }),
    },
  );

  const store = new MemoryVectorStore(options.queryEmbeddingProvider);
  await store.addVectors(
    embeddedDocuments.map(({ embedding }) => embedding),
    embeddedDocuments.map(({ document }) => document),
  );

  return {
    store,
    stats: {
      loadedFileCount: files.length,
      sourceDocumentCount: documents.length,
      headingSectionCount: headingSections.length,
      finalChunkCount: chunks.length,
      embeddedDocumentCount: embeddedDocuments.length,
      submittedVectorCount: embeddedDocuments.length,
    },
  };
}
