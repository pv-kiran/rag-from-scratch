import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import type { Document } from "@langchain/core/documents";
import { loadMarkdownFiles } from "../document-loader.js";
import { splitDocumentsByHeading } from "../document-splitter.js";
import { toDocuments } from "../document-transformer.js";
import { splitOversizedDocuments } from "../recursive-splitter.js";

export interface ExperimentConfig {
  id: string;
  chunkSize: number;
  chunkOverlap: number;
}

export interface ChunkingMetrics {
  sectionsRequiringSplit: number;
  finalChunkCount: number;
  minimumChunkLength: number | null;
  maximumChunkLength: number | null;
  averageChunkLength: number | null;
  medianChunkLength: number | null;
  chunksBelow50: number;
  chunksBelow100: number;
  headingOnlyChunks: number;
  fragmentedCodeCandidates: number;
  chunksOverLimit: number;
  totalOutputCharacters: number;
  netCharacterChange: number;
  adjacentPartPairs: number;
  averageExactBoundaryMatch: number | null;
  pairsWithoutExactBoundaryMatch: number;
  percentWithoutExactBoundaryMatch: number;
}

export const EXPERIMENT_CONFIGS: readonly ExperimentConfig[] = [
  { id: "A", chunkSize: 500, chunkOverlap: 75 },
  { id: "B", chunkSize: 1000, chunkOverlap: 150 },
  { id: "C", chunkSize: 1500, chunkOverlap: 225 },
  { id: "D", chunkSize: 1000, chunkOverlap: 0 },
];

/** Calculates descriptive metrics without changing either input array or its Documents. */
export function calculateChunkingMetrics(
  headingChunks: readonly Document[],
  finalChunks: readonly Document[],
  config: ExperimentConfig,
  originalCharacterCount: number,
): ChunkingMetrics {
  const lengths = finalChunks.map((chunk) => chunk.pageContent.length).sort((a, b) => a - b);
  const totalOutputCharacters = lengths.reduce((sum, length) => sum + length, 0);
  const boundaryMatches = getAdjacentBoundaryMatches(finalChunks);
  const pairsWithoutExactBoundaryMatch = boundaryMatches.filter((length) => length === 0).length;

  return {
    sectionsRequiringSplit: headingChunks.filter((chunk) => chunk.pageContent.length > config.chunkSize).length,
    finalChunkCount: lengths.length,
    minimumChunkLength: lengths.length === 0 ? null : lengths[0],
    maximumChunkLength: lengths.length === 0 ? null : lengths.at(-1)!,
    averageChunkLength: lengths.length === 0 ? null : totalOutputCharacters / lengths.length,
    medianChunkLength: calculateMedian(lengths),
    chunksBelow50: lengths.filter((length) => length < 50).length,
    chunksBelow100: lengths.filter((length) => length < 100).length,
    headingOnlyChunks: finalChunks.filter((chunk) => isHeadingOnlyChunk(chunk.pageContent)).length,
    fragmentedCodeCandidates: finalChunks.filter((chunk) => isFragmentedCodeCandidate(chunk.pageContent)).length,
    chunksOverLimit: lengths.filter((length) => length > config.chunkSize).length,
    totalOutputCharacters,
    netCharacterChange: totalOutputCharacters - originalCharacterCount,
    adjacentPartPairs: boundaryMatches.length,
    averageExactBoundaryMatch:
      boundaryMatches.length === 0
        ? null
        : boundaryMatches.reduce((sum, length) => sum + length, 0) / boundaryMatches.length,
    pairsWithoutExactBoundaryMatch,
    percentWithoutExactBoundaryMatch:
      boundaryMatches.length === 0 ? 0 : (pairsWithoutExactBoundaryMatch / boundaryMatches.length) * 100,
  };
}

/** Returns the conventional median, or null when there are no measurements. */
export function calculateMedian(values: readonly number[]): number | null {
  if (values.length === 0) return null;

  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[middle - 1] + sorted[middle]) / 2 : sorted[middle];
}

/** Heuristic: every nonblank line must be an ATX heading; fenced code is content. */
export function isHeadingOnlyChunk(content: string): boolean {
  const lines = content.split(/\r?\n/).filter((line) => line.trim().length > 0);
  if (lines.length === 0) return false;

  return lines.every((line) => /^ {0,3}#{1,6}(?:[ \t]+.*|[ \t]*)$/.test(line));
}

/** Heuristic candidate detector for unmatched fences or unpaired uppercase MDX components. */
export function isFragmentedCodeCandidate(content: string): boolean {
  if (hasUnbalancedFence(content)) return true;

  const withoutFencedBlocks = removeFencedBlocks(content);
  const componentCounts = new Map<string, { open: number; close: number }>();
  const componentTags = /<\/?([A-Z][A-Za-z0-9.]*)\b[^>]*>/g;

  for (const match of withoutFencedBlocks.matchAll(componentTags)) {
    const tag = match[1];
    const text = match[0];
    if (text.endsWith("/>") || text.startsWith("</")) {
      if (text.startsWith("</")) {
        const counts = componentCounts.get(tag) ?? { open: 0, close: 0 };
        counts.close += 1;
        componentCounts.set(tag, counts);
      }
      continue;
    }

    const counts = componentCounts.get(tag) ?? { open: 0, close: 0 };
    counts.open += 1;
    componentCounts.set(tag, counts);
  }

  return [...componentCounts.values()].some((counts) => counts.open !== counts.close);
}

function hasUnbalancedFence(content: string): boolean {
  let openFence: { marker: string; length: number } | undefined;

  for (const line of content.split(/\r?\n/)) {
    if (openFence) {
      const close = /^ {0,3}(`+|~+)[ \t]*$/.exec(line);
      if (close && close[1][0] === openFence.marker && close[1].length >= openFence.length) {
        openFence = undefined;
      }
      continue;
    }

    const opening = /^ {0,3}(`{3,}|~{3,})/.exec(line);
    if (opening) openFence = { marker: opening[1][0], length: opening[1].length };
  }

  return openFence !== undefined;
}

function removeFencedBlocks(content: string): string {
  const keptLines: string[] = [];
  let openFence: { marker: string; length: number } | undefined;

  for (const line of content.split(/\r?\n/)) {
    if (openFence) {
      const close = /^ {0,3}(`+|~+)[ \t]*$/.exec(line);
      if (close && close[1][0] === openFence.marker && close[1].length >= openFence.length) {
        openFence = undefined;
      }
      continue;
    }

    const opening = /^ {0,3}(`{3,}|~{3,})/.exec(line);
    if (opening) {
      openFence = { marker: opening[1][0], length: opening[1].length };
    } else {
      keptLines.push(line);
    }
  }

  return keptLines.join("\n");
}

/** Computes exact suffix/prefix text matches between adjacent parts of each heading section. */
export function getAdjacentBoundaryMatches(finalChunks: readonly Document[]): number[] {
  const sections = new Map<string, Document[]>();

  for (const chunk of finalChunks) {
    const source = chunk.metadata.source;
    const chunkIndex = chunk.metadata.chunkIndex;
    const partIndex = chunk.metadata.partIndex;
    if (typeof source !== "string" || typeof chunkIndex !== "number" || typeof partIndex !== "number") continue;

    const key = `${source}\0${chunkIndex}`;
    const parts = sections.get(key) ?? [];
    parts.push(chunk);
    sections.set(key, parts);
  }

  const matches: number[] = [];
  for (const parts of sections.values()) {
    parts.sort((left, right) => left.metadata.partIndex - right.metadata.partIndex);
    for (let index = 1; index < parts.length; index += 1) {
      matches.push(longestSuffixPrefix(parts[index - 1].pageContent, parts[index].pageContent));
    }
  }

  return matches;
}

export async function runChunkingExperiment(docsDirectory: string): Promise<void> {
  const files = await loadMarkdownFiles(docsDirectory);
  const documents = toDocuments(files);
  const headingChunks = splitDocumentsByHeading(documents);
  const originalCharacterCount = documents.reduce((sum, document) => sum + document.pageContent.length, 0);
  const originalSnapshot = snapshotDocuments(documents);
  const headingSnapshot = snapshotDocuments(headingChunks);
  const experimentResults: Array<{ config: ExperimentConfig; chunks: Document[]; metrics: ChunkingMetrics }> = [];

  for (const config of EXPERIMENT_CONFIGS) {
    const chunks = await splitOversizedDocuments(headingChunks, config);
    const metrics = calculateChunkingMetrics(headingChunks, chunks, config, originalCharacterCount);
    assert.equal(metrics.chunksOverLimit, 0, `Experiment ${config.id} produced chunks over its configured size.`);
    experimentResults.push({ config, chunks, metrics });
  }

  assert.deepEqual(snapshotDocuments(documents), originalSnapshot, "The experiment mutated source Documents.");
  assert.deepEqual(snapshotDocuments(headingChunks), headingSnapshot, "The experiment mutated heading chunks.");

  const isPinnedDataset = await isPinnedTailwindDataset(docsDirectory, files.map((file) => file.path));
  const baseline = experimentResults.find((result) => result.config.id === "B")!;
  if (isPinnedDataset) {
    assert.equal(documents.length, 56, "Pinned Tailwind corpus Document count changed.");
    assert.equal(headingChunks.length, 563, "Pinned Tailwind heading chunk count changed.");
    assert.equal(baseline.chunks.length, 1246, "Pinned Tailwind baseline chunk count changed.");
  }

  printComparisonTable(experimentResults);
  printQualityExamples(baseline.chunks);
  printLargestSectionComparison(headingChunks, experimentResults);
  console.log(`Original Documents: ${documents.length}; heading chunks: ${headingChunks.length}; original characters: ${originalCharacterCount}.`);
  console.log(`Pinned Tailwind dataset checks: ${isPinnedDataset ? "passed" : "not applicable to this custom dataset"}.`);
}

async function isPinnedTailwindDataset(docsDirectory: string, loadedPaths: readonly string[]): Promise<boolean> {
  const expectedDirectory = path.resolve("docs/tailwind-v4");
  if (path.resolve(docsDirectory).toLowerCase() !== expectedDirectory.toLowerCase()) return false;

  try {
    const manifestPath = path.resolve("dataset-manifest.json");
    const manifest = JSON.parse(await readFile(manifestPath, "utf8")) as {
      repositoryUrl?: string;
      localDirectory?: string;
      upstreamCommitSha?: string;
      fileCount?: number;
      selectedFilenames?: string[];
    };
    const pathsMatch = [...loadedPaths].sort().join("\n") === [...(manifest.selectedFilenames ?? [])].sort().join("\n");
    return manifest.repositoryUrl === "https://github.com/tailwindlabs/tailwindcss.com" &&
      manifest.localDirectory === "docs/tailwind-v4" &&
      /^[a-f0-9]{40}$/i.test(manifest.upstreamCommitSha ?? "") &&
      manifest.fileCount === 56 &&
      pathsMatch;
  } catch {
    return false;
  }
}

function printComparisonTable(results: readonly { config: ExperimentConfig; metrics: ChunkingMetrics }[]): void {
  const rows = results.map(({ config, metrics }) => ({
    config: config.id,
    size: config.chunkSize,
    overlap: config.chunkOverlap,
    sectionsSplit: metrics.sectionsRequiringSplit,
    chunks: metrics.finalChunkCount,
    min: metrics.minimumChunkLength,
    max: metrics.maximumChunkLength,
    average: round(metrics.averageChunkLength),
    median: metrics.medianChunkLength,
    under50: metrics.chunksBelow50,
    under100: metrics.chunksBelow100,
    headingOnly: metrics.headingOnlyChunks,
    fragmentedCandidates: metrics.fragmentedCodeCandidates,
    overLimit: metrics.chunksOverLimit,
    outputCharacters: metrics.totalOutputCharacters,
    netCharacters: metrics.netCharacterChange,
    averageBoundaryMatch: round(metrics.averageExactBoundaryMatch),
    noMatchPairs: `${metrics.pairsWithoutExactBoundaryMatch}/${metrics.adjacentPartPairs} (${round(metrics.percentWithoutExactBoundaryMatch)}%)`,
  }));

  console.log("Chunking experiment comparison (character lengths, not token counts):");
  console.table(rows);
}

function printQualityExamples(chunks: readonly Document[]): void {
  const shortest = [...chunks].sort((left, right) => left.pageContent.length - right.pageContent.length);
  printChunkExample("One-character chunk", shortest.find((chunk) => chunk.pageContent.length === 1));
  printChunkExample("Other very short chunk", shortest.find((chunk) => chunk.pageContent.length > 1 && chunk.pageContent.length < 50));
  printChunkExample("Heading-only chunk (heuristic)", chunks.find((chunk) => isHeadingOnlyChunk(chunk.pageContent)));
  const codeCandidate = chunks.find((chunk) => isFragmentedCodeCandidate(chunk.pageContent));
  printChunkExample("Fragmented code/MDX candidate (heuristic)", codeCandidate, true);
}

function printLargestSectionComparison(
  headingChunks: readonly Document[],
  results: readonly { config: ExperimentConfig; chunks: Document[] }[],
): void {
  const largest = [...headingChunks].sort((left, right) => right.pageContent.length - left.pageContent.length)[0];
  if (!largest) {
    console.log("No heading section is available for the size comparison.");
    return;
  }

  console.log("Largest original heading section across configurations A, B and C:");
  for (const result of results.filter(({ config }) => ["A", "B", "C"].includes(config.id))) {
    const parts = result.chunks
      .filter((chunk) => chunk.metadata.source === largest.metadata.source && chunk.metadata.chunkIndex === largest.metadata.chunkIndex)
      .sort((left, right) => left.metadata.partIndex - right.metadata.partIndex);
    console.log(JSON.stringify({
      config: result.config.id,
      source: largest.metadata.source,
      headingPath: largest.metadata.headingPath,
      originalCharacters: largest.pageContent.length,
      parts: parts.length,
      firstPartLengths: parts.slice(0, 3).map((part) => part.pageContent.length),
      lastPartLengths: parts.slice(-3).map((part) => part.pageContent.length),
      firstPartPreview: parts[0]?.pageContent.slice(0, 100),
    }));
  }
}

function printChunkExample(label: string, chunk: Document | undefined, showCodeMarker = false): void {
  if (!chunk) {
    console.log(`${label}: none found.`);
    return;
  }

  const markerIndex = showCodeMarker ? chunk.pageContent.search(/`{3,}|~{3,}|<\/?[A-Z][A-Za-z0-9.]*/) : -1;
  const previewStart = markerIndex < 0 ? 0 : Math.max(0, markerIndex - 30);
  const preview = chunk.pageContent.slice(previewStart, previewStart + 120).replace(/\r/g, "\\r").replace(/\n/g, "\\n");
  console.log(`${label}: ${JSON.stringify({
    source: chunk.metadata.source,
    headingPath: chunk.metadata.headingPath,
    chunkIndex: chunk.metadata.chunkIndex,
    partIndex: chunk.metadata.partIndex,
    partCount: chunk.metadata.partCount,
    characters: chunk.pageContent.length,
    preview,
  })}`);
}

function snapshotDocuments(documents: readonly Document[]) {
  return documents.map((document) => ({ pageContent: document.pageContent, metadata: structuredClone(document.metadata) }));
}

function longestSuffixPrefix(left: string, right: string): number {
  const limit = Math.min(left.length, right.length);
  for (let length = limit; length > 0; length -= 1) {
    if (left.endsWith(right.slice(0, length))) return length;
  }
  return 0;
}

function round(value: number | null): number | null {
  return value === null ? null : Math.round(value * 100) / 100;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const docsDirectory = path.resolve(process.argv[2] ?? "docs/tailwind-v4");
  await runChunkingExperiment(docsDirectory);
}
