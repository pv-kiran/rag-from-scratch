import { readdir } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { Document } from "@langchain/core/documents";
import type { LoadedFile } from "../document-loader.js";
import { loadMarkdownFiles } from "../document-loader.js";
import { toDocuments } from "../document-transformer.js";
import { splitDocumentsByHeading } from "../document-splitter.js";
import { splitOversizedDocuments, type RecursiveSplitterConfig } from "../recursive-splitter.js";
import type { EmbeddingProvider } from "../document-embedding-service.js";

export const BASELINE_SPLITTER_CONFIG: RecursiveSplitterConfig = {
  chunkSize: 1000,
  chunkOverlap: 150,
};

export interface PreparedDocuments {
  files: LoadedFile[];
  documents: Document[];
  headingChunks: Document[];
  chunks: Document[];
}

export interface DeterministicFakeProvider extends EmbeddingProvider {
  batchSizes: number[];
  submittedDocuments: number;
}

/** Runs the existing file-to-chunk pipeline without initializing an embedding provider. */
export async function prepareDocumentChunks(
  directory: string,
  config: RecursiveSplitterConfig = BASELINE_SPLITTER_CONFIG,
): Promise<PreparedDocuments> {
  const files = await loadMarkdownFiles(directory);
  const documents = toDocuments(files);
  const headingChunks = splitDocumentsByHeading(documents);
  const chunks = await splitOversizedDocuments(headingChunks, config);

  return { files, documents, headingChunks, chunks };
}

/** Returns all regular files recursively, using forward slashes for portable paths. */
export async function listRelativeFiles(directory: string): Promise<string[]> {
  const files: string[] = [];

  async function visit(currentDirectory: string): Promise<void> {
    const entries = await readdir(currentDirectory, { withFileTypes: true });
    for (const entry of entries) {
      const entryPath = path.join(currentDirectory, entry.name);
      if (entry.isDirectory()) {
        await visit(entryPath);
      } else if (entry.isFile()) {
        files.push(path.relative(directory, entryPath).split(path.sep).join("/"));
      } else {
        throw new Error("Fixture and dataset directories may contain only regular files and directories.");
      }
    }
  }

  await visit(directory);
  return files.sort((left, right) => left.localeCompare(right));
}

export function assertExactFileList(
  actualPaths: readonly string[],
  expectedPaths: readonly string[],
  label: string,
): void {
  const actual = [...actualPaths].sort((left, right) => left.localeCompare(right));
  const expected = [...expectedPaths].sort((left, right) => left.localeCompare(right));
  if (actual.length !== expected.length || actual.some((item, index) => item !== expected[index])) {
    throw new Error(`${label} file list did not match its expected manifest.`);
  }
}

/** Generates deterministic, text-dependent four-value fixtures; collisions are possible. */
export function deterministicFourDimensionalVector(text: string): number[] {
  let hash = 2166136261;
  for (const character of text) {
    hash = Math.imul(hash ^ character.codePointAt(0)!, 16777619);
  }

  const vector: number[] = [];
  for (let dimension = 0; dimension < 4; dimension += 1) {
    hash = Math.imul(hash ^ (dimension + 1), 16777619);
    let value = ((hash >>> 0) / 0xffffffff) * 2 - 1;
    if (value === 0) value = 0.25;
    vector.push(value);
  }

  return vector;
}

export function createDeterministicFakeProvider(): DeterministicFakeProvider {
  return {
    batchSizes: [],
    submittedDocuments: 0,
    async embedDocuments(texts: string[]): Promise<number[][]> {
      this.batchSizes.push(texts.length);
      this.submittedDocuments += texts.length;
      return texts.map(deterministicFourDimensionalVector);
    },
  };
}

export function projectRootFromCompiledExperiment(): string {
  return path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
}
