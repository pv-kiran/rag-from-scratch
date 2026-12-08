import { Document } from "@langchain/core/documents";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";

export interface RecursiveSplitterConfig {
  chunkSize: number;
  chunkOverlap: number;
}

const DEFAULT_CONFIG: RecursiveSplitterConfig = {
  chunkSize: 1000,
  chunkOverlap: 150,
};

/** Recursively splits only oversized heading chunks, keeping each heading section independent. */
export async function splitOversizedDocuments(
  documents: readonly Document[],
  config: Partial<RecursiveSplitterConfig> = {},
): Promise<Document[]> {
  const options = { ...DEFAULT_CONFIG, ...config };
  validateConfig(options);

  const splitter = new RecursiveCharacterTextSplitter(options);
  const finalDocuments: Document[] = [];

  for (const document of documents) {
    const parts =
      document.pageContent.length > options.chunkSize
        ? await splitter.splitText(document.pageContent)
        : [document.pageContent];
    const resolvedParts = parts.length > 0 ? parts : [document.pageContent];

    for (const part of resolvedParts) {
      if (part.length > options.chunkSize) {
        throw new Error(
          `RecursiveCharacterTextSplitter produced a ${part.length}-character chunk, exceeding chunkSize ${options.chunkSize}.`,
        );
      }
    }

    const headingPath = Array.isArray(document.metadata.headingPath)
      ? [...document.metadata.headingPath]
      : undefined;

    resolvedParts.forEach((pageContent, partIndex) => {
      finalDocuments.push(
        new Document({
          pageContent,
          metadata: {
            ...document.metadata,
            ...(headingPath === undefined ? {} : { headingPath: [...headingPath] }),
            partIndex,
            partCount: resolvedParts.length,
          },
        }),
      );
    });
  }

  return finalDocuments;
}

function validateConfig(config: RecursiveSplitterConfig): void {
  if (!Number.isInteger(config.chunkSize) || config.chunkSize <= 0) {
    throw new Error("chunkSize must be a positive integer.");
  }

  if (!Number.isInteger(config.chunkOverlap) || config.chunkOverlap < 0) {
    throw new Error("chunkOverlap must be a non-negative integer.");
  }

  if (config.chunkOverlap >= config.chunkSize) {
    throw new Error("chunkOverlap must be less than chunkSize.");
  }
}
