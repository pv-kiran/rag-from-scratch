import assert from "node:assert/strict";
import test from "node:test";
import { Document } from "@langchain/core/documents";
import { splitOversizedDocuments } from "../dist/recursive-splitter.js";
import {
  calculateChunkingMetrics,
  calculateMedian,
  getAdjacentBoundaryMatches,
  isFragmentedCodeCandidate,
  isHeadingOnlyChunk,
} from "../dist/experiments/chunking-experiment.js";

const config = { id: "test", chunkSize: 20, chunkOverlap: 0 };

test("calculates odd and even medians and handles an empty collection", () => {
  assert.equal(calculateMedian([9, 1, 5]), 5);
  assert.equal(calculateMedian([8, 2, 6, 4]), 5);
  assert.equal(calculateMedian([]), null);
});

test("handles empty chunk collections and sections with no adjacent part pairs", () => {
  const metrics = calculateChunkingMetrics([], [], config, 0);

  assert.equal(metrics.finalChunkCount, 0);
  assert.equal(metrics.minimumChunkLength, null);
  assert.equal(metrics.maximumChunkLength, null);
  assert.equal(metrics.averageChunkLength, null);
  assert.equal(metrics.medianChunkLength, null);
  assert.equal(metrics.averageExactBoundaryMatch, null);
  assert.equal(metrics.adjacentPartPairs, 0);
  assert.equal(metrics.pairsWithoutExactBoundaryMatch, 0);
  assert.equal(metrics.percentWithoutExactBoundaryMatch, 0);
  assert.deepEqual(getAdjacentBoundaryMatches([]), []);
});

test("counts exact boundary matches within sections and keeps sections separate", () => {
  const chunks = [
    new Document({ pageContent: "alpha-MATCH", metadata: { source: "one.mdx", chunkIndex: 0, partIndex: 0 } }),
    new Document({ pageContent: "MATCH-beta", metadata: { source: "one.mdx", chunkIndex: 0, partIndex: 1 } }),
    new Document({ pageContent: "other-start", metadata: { source: "one.mdx", chunkIndex: 1, partIndex: 0 } }),
    new Document({ pageContent: "no-match", metadata: { source: "one.mdx", chunkIndex: 1, partIndex: 1 } }),
  ];

  assert.deepEqual(getAdjacentBoundaryMatches(chunks), [5, 0]);
  const metrics = calculateChunkingMetrics([], chunks, config, 0);
  assert.equal(metrics.averageExactBoundaryMatch, 2.5);
  assert.equal(metrics.pairsWithoutExactBoundaryMatch, 1);
  assert.equal(metrics.percentWithoutExactBoundaryMatch, 50);
});

test("an exact boundary match may occur when configured overlap is zero", () => {
  const chunks = [
    new Document({ pageContent: "before-shared", metadata: { source: "coincidence.mdx", chunkIndex: 0, partIndex: 0 } }),
    new Document({ pageContent: "shared-after", metadata: { source: "coincidence.mdx", chunkIndex: 0, partIndex: 1 } }),
  ];

  assert.equal(config.chunkOverlap, 0);
  assert.deepEqual(getAdjacentBoundaryMatches(chunks), [6]);
});

test("classifies heading-only and fragmented code examples heuristically", () => {
  assert.equal(isHeadingOnlyChunk("## Grid\n\n### Columns\n"), true);
  assert.equal(isHeadingOnlyChunk("## Grid\nDescription."), false);
  assert.equal(isHeadingOnlyChunk("## Grid\n```md\n## Hidden\n```"), false);
  assert.equal(isHeadingOnlyChunk(" \n\t"), false);

  assert.equal(isFragmentedCodeCandidate("```tsx\n<div>example</div>"), true);
  assert.equal(isFragmentedCodeCandidate("```tsx\n<div>example</div>\n```"), false);
  assert.equal(isFragmentedCodeCandidate("<Example>content"), true);
  assert.equal(isFragmentedCodeCandidate("<Example>content</Example>"), false);
});

test("runs all experiment configs deterministically without mutating shared heading chunks", async () => {
  const headingChunks = [
    new Document({
      pageContent: `## Layout\n${"grid values ".repeat(30)}`,
      metadata: { source: "layout.mdx", headingPath: ["Layout"], chunkIndex: 0 },
    }),
    new Document({ pageContent: "## Short\nBody.", metadata: { source: "short.mdx", headingPath: ["Short"], chunkIndex: 0 } }),
  ];
  const before = headingChunks.map((chunk) => ({ pageContent: chunk.pageContent, metadata: structuredClone(chunk.metadata) }));
  const configs = [
    { id: "A", chunkSize: 50, chunkOverlap: 5 },
    { id: "B", chunkSize: 100, chunkOverlap: 10 },
    { id: "C", chunkSize: 150, chunkOverlap: 15 },
    { id: "D", chunkSize: 100, chunkOverlap: 0 },
  ];

  for (const experimentConfig of configs) {
    const first = await splitOversizedDocuments(headingChunks, experimentConfig);
    const second = await splitOversizedDocuments(headingChunks, experimentConfig);
    assert.deepEqual(
      first.map((chunk) => ({ pageContent: chunk.pageContent, metadata: chunk.metadata })),
      second.map((chunk) => ({ pageContent: chunk.pageContent, metadata: chunk.metadata })),
    );
    assert(first.every((chunk) => chunk.pageContent.length <= experimentConfig.chunkSize));
    calculateChunkingMetrics(headingChunks, first, experimentConfig, 400);
  }

  assert.deepEqual(
    headingChunks.map((chunk) => ({ pageContent: chunk.pageContent, metadata: chunk.metadata })),
    before,
  );
});
