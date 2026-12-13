import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import path from "node:path";
import type { PreparedDocuments } from "./document-embedding-integration.js";
import { assertExactFileList, listRelativeFiles, prepareDocumentChunks } from "./document-embedding-integration.js";

export const SYNTHETIC_FIXTURE_FILES = [
  "flex-layout.md",
  "grid-layout.md",
  "responsive-layout.md",
  "typography.md",
] as const;

export const SYNTHETIC_FIXTURE_SHA256: Readonly<Record<(typeof SYNTHETIC_FIXTURE_FILES)[number], string>> = {
  "flex-layout.md": "aab3294c3a25565ac4cf1a56ae1392f9b11a23ccde0aafc38a6dd8d35bfa442b",
  "grid-layout.md": "bfff060a9f5c534490a60530b7fc0d802055740f3deab127dc8d28a45761a0ee",
  "responsive-layout.md": "c708899688a72affd92b6c5ca8eaec7b45e5733b20629e043767ea89f0804da8",
  "typography.md": "3f68845a353006697bc1e9ccb6f174eaff4205f8c99855f4f9afc069bbec965d",
};

export const APPROVED_LIVE_QUESTIONS = [
  { text: "How can I arrange elements in columns that share available space?", expectedSource: "grid-layout.md" },
  { text: "How can I center items using flexbox?", expectedSource: "flex-layout.md" },
  { text: "How should a layout adapt on a smaller screen?", expectedSource: "responsive-layout.md" },
  { text: "How should text size adapt on a small screen?", expectedSource: "typography.md" },
  { text: "What is the capital of Japan?", expectedSource: undefined },
] as const;

export function validateLiveArguments(args: readonly string[]): void {
  if (args.length !== 0) throw new Error("The live knowledge base experiment does not accept command-line arguments.");
}

export function validateSyntheticFixtureFileList(paths: readonly string[]): void {
  assertExactFileList(paths, SYNTHETIC_FIXTURE_FILES, "Synthetic fixture");
}

export function validateSyntheticFixtureHashes(
  files: readonly { path: string; bytes: Uint8Array }[],
): void {
  validateSyntheticFixtureFileList(files.map((file) => file.path));
  for (const file of files) {
    const expected = SYNTHETIC_FIXTURE_SHA256[file.path as keyof typeof SYNTHETIC_FIXTURE_SHA256];
    const actual = createHash("sha256").update(file.bytes).digest("hex");
    if (actual !== expected) throw new Error(`Synthetic fixture integrity check failed for ${file.path}.`);
  }
}

export function validatePreparedSyntheticFixture(prepared: PreparedDocuments): void {
  validateSyntheticFixtureFileList(prepared.files.map((file) => file.path));
  if (prepared.files.length !== 4 || prepared.documents.length !== 4 || prepared.headingChunks.length !== 12 || prepared.chunks.length !== 12) {
    throw new Error("Synthetic fixture preflight did not produce the approved 4 Documents and 12 chunks.");
  }
  if (!prepared.chunks.every((chunk) =>
    chunk.pageContent.split(/\r?\n/).some((line) => line.trim().length > 0 && !/^ {0,3}#{1,6}\s/.test(line)),
  )) {
    throw new Error("Synthetic fixture preflight found a chunk without meaningful prose.");
  }
}

export async function preflightSyntheticFixtureDirectory(directory: string): Promise<PreparedDocuments> {
  const diskPaths = await listRelativeFiles(directory);
  validateSyntheticFixtureFileList(diskPaths);
  const rawFiles = await Promise.all(SYNTHETIC_FIXTURE_FILES.map(async (file) => ({
    path: file,
    bytes: await readFile(path.join(directory, file)),
  })));
  validateSyntheticFixtureHashes(rawFiles);

  const prepared = await prepareDocumentChunks(directory);
  validatePreparedSyntheticFixture(prepared);
  for (const file of prepared.files) {
    const raw = rawFiles.find((candidate) => candidate.path === file.path);
    if (!raw || new TextDecoder("utf-8", { fatal: true }).decode(raw.bytes) !== file.content) {
      throw new Error(`Synthetic fixture changed during preflight for ${file.path}.`);
    }
  }
  return prepared;
}
