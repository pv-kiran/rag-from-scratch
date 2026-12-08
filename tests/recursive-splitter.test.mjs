import assert from "node:assert/strict";
import { readFile, readdir } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { Document } from "@langchain/core/documents";
import { splitDocumentsByHeading } from "../dist/document-splitter.js";
import { splitOversizedDocuments } from "../dist/recursive-splitter.js";

test("keeps chunks below and exactly at the configured size unchanged", async () => {
  const below = "small content";
  const exactlyAtLimit = "x".repeat(20);
  const input = [
    new Document({ pageContent: below, metadata: { source: "below.mdx", chunkIndex: 0 } }),
    new Document({ pageContent: exactlyAtLimit, metadata: { source: "exact.mdx", chunkIndex: 1 } }),
  ];

  const output = await splitOversizedDocuments(input, { chunkSize: 20, chunkOverlap: 4 });

  assert.deepEqual(output.map((document) => document.pageContent), [below, exactlyAtLimit]);
  assert.deepEqual(output.map((document) => [document.metadata.partIndex, document.metadata.partCount]), [[0, 1], [0, 1]]);
  assert(output.every((document) => document instanceof Document));
});

test("recursively splits oversized sections and respects the configured character limit", async () => {
  const pageContent = Array.from({ length: 18 }, (_, index) => `Paragraph ${index}: ${"utility-class ".repeat(8)}`).join("\n\n");
  const input = new Document({ pageContent, metadata: { source: "grid.mdx", headingPath: ["Grid"], chunkIndex: 3 } });
  const output = await splitOversizedDocuments([input], { chunkSize: 120, chunkOverlap: 20 });

  assert(output.length > 1);
  assert(output.every((document) => document.pageContent.length <= 120));
  assert.deepEqual(output.map((document) => document.metadata.partIndex), output.map((_, index) => index));
  assert(output.every((document) => document.metadata.partCount === output.length));
  assert(output.every((document) => document.metadata.chunkIndex === 3));
});

test("shows that oversized text may lose boundary whitespace during recursive merging", async () => {
  const pageContent = `\n\n${"alpha ".repeat(300)}\n\n`;
  const output = await splitOversizedDocuments(
    [new Document({ pageContent, metadata: { source: "whitespace.mdx", headingPath: ["Example"], chunkIndex: 0 } })],
    { chunkSize: 100, chunkOverlap: 10 },
  );

  assert(pageContent.startsWith("\n"));
  assert(output.length > 1);
  assert(!output[0].pageContent.startsWith("\n"));
  assert(!output.at(-1).pageContent.endsWith("\n"));
});

test("preserves source metadata and heading hierarchy without mutating input Documents", async () => {
  const headingPath = ["Layout", "Grid"];
  const inputMetadata = { source: "grid.mdx", title: "Grid", headingPath, chunkIndex: 7, category: "layout" };
  const input = new Document({ pageContent: "A short section.", metadata: inputMetadata });
  const beforeMetadata = structuredClone(input.metadata);
  const beforeContent = input.pageContent;

  const output = await splitOversizedDocuments([input]);

  assert.deepEqual(output[0].metadata, {
    source: "grid.mdx",
    title: "Grid",
    headingPath: ["Layout", "Grid"],
    chunkIndex: 7,
    category: "layout",
    partIndex: 0,
    partCount: 1,
  });
  assert.notStrictEqual(output[0].metadata.headingPath, input.metadata.headingPath);
  assert.deepEqual(input.metadata, beforeMetadata);
  assert.strictEqual(input.metadata.headingPath, headingPath);
  assert.equal(input.pageContent, beforeContent);
});

test("gives every part an independent headingPath array", async () => {
  const input = new Document({
    pageContent: Array.from({ length: 10 }, (_, index) => `Section ${index}: ${"grid content ".repeat(8)}`).join("\n\n"),
    metadata: { source: "grid.mdx", headingPath: ["Layout", "Grid"], chunkIndex: 2 },
  });
  const output = await splitOversizedDocuments([input], { chunkSize: 100, chunkOverlap: 15 });

  assert(output.length > 1);
  assert.notStrictEqual(output[0].metadata.headingPath, output[1].metadata.headingPath);
  output[0].metadata.headingPath.push("Changed");
  assert.deepEqual(output[1].metadata.headingPath, ["Layout", "Grid"]);
  assert.deepEqual(input.metadata.headingPath, ["Layout", "Grid"]);
});

test("rejects invalid chunk size and overlap configuration", async () => {
  const input = [new Document({ pageContent: "text", metadata: {} })];

  await assert.rejects(splitOversizedDocuments(input, { chunkSize: 0 }), /chunkSize must be a positive integer/);
  await assert.rejects(splitOversizedDocuments(input, { chunkSize: 1.5 }), /chunkSize must be a positive integer/);
  await assert.rejects(splitOversizedDocuments(input, { chunkOverlap: -1 }), /chunkOverlap must be a non-negative integer/);
  await assert.rejects(splitOversizedDocuments(input, { chunkOverlap: 1.5 }), /chunkOverlap must be a non-negative integer/);
  await assert.rejects(splitOversizedDocuments(input, { chunkSize: 10, chunkOverlap: 10 }), /chunkOverlap must be less than chunkSize/);
});

test("is deterministic and never combines separate heading sections", async () => {
  const headingChunks = splitDocumentsByHeading([
    new Document({ pageContent: `## First\n${"alpha ".repeat(80)}\n## Second\n${"beta ".repeat(80)}`, metadata: { source: "two-sections.mdx" } }),
  ]);
  const firstRun = await splitOversizedDocuments(headingChunks, { chunkSize: 100, chunkOverlap: 20 });
  const secondRun = await splitOversizedDocuments(headingChunks, { chunkSize: 100, chunkOverlap: 20 });

  assert.deepEqual(
    firstRun.map((document) => [document.pageContent, document.metadata]),
    secondRun.map((document) => [document.pageContent, document.metadata]),
  );

  const firstSectionParts = firstRun.filter((document) => document.metadata.chunkIndex === 0);
  const secondSectionParts = firstRun.filter((document) => document.metadata.chunkIndex === 1);
  assert(firstSectionParts.some((document) => document.pageContent.includes("alpha")));
  assert(secondSectionParts.some((document) => document.pageContent.includes("beta")));
  assert(firstSectionParts.every((document) => !document.pageContent.includes("beta")));
  assert(secondSectionParts.every((document) => !document.pageContent.includes("alpha")));
  assert.deepEqual(firstSectionParts.map((document) => document.metadata.headingPath), firstSectionParts.map(() => ["First"]));
  assert.deepEqual(secondSectionParts.map((document) => document.metadata.headingPath), secondSectionParts.map(() => ["Second"]));
});

test("inspects recursive split statistics and overlap on the complete local dataset", async (context) => {
  const datasetDirectory = fileURLToPath(new URL("../docs/tailwind-v4/", import.meta.url));
  let filenames;

  try {
    filenames = (await readdir(datasetDirectory)).filter((name) => name.endsWith(".mdx")).sort();
  } catch (error) {
    if (error.code === "ENOENT") {
      context.skip("The local Git-ignored Tailwind dataset is not present.");
      return;
    }
    throw error;
  }

  const manifestPath = fileURLToPath(new URL("../dataset-manifest.json", import.meta.url));
  const manifest = JSON.parse(await readFile(manifestPath, "utf8"));
  assert.equal(filenames.length, manifest.fileCount);
  assert.deepEqual(filenames, [...manifest.selectedFilenames].sort());

  const documents = await Promise.all(
    filenames.map(async (filename) =>
      new Document({
        pageContent: await readFile(path.join(datasetDirectory, filename), "utf8"),
        metadata: { source: filename },
      }),
    ),
  );
  const headingChunks = splitDocumentsByHeading(documents);
  const finalChunks = await splitOversizedDocuments(headingChunks);

  assert.equal(documents.length, 56);
  assert(finalChunks.every((chunk) => chunk.pageContent.length <= 1000));

  const lengths = finalChunks.map((chunk) => chunk.pageContent.length);
  const grouped = new Map();
  for (const chunk of finalChunks) {
    const key = `${chunk.metadata.source}:${chunk.metadata.chunkIndex}`;
    const parts = grouped.get(key) ?? [];
    parts.push(chunk);
    grouped.set(key, parts);
  }
  const splitSections = [...grouped.values()].filter((parts) => parts.length > 1);
  for (const parts of grouped.values()) {
    parts.sort((left, right) => left.metadata.partIndex - right.metadata.partIndex);
    assert.deepEqual(parts.map((part) => part.metadata.partIndex), parts.map((_, index) => index));
    assert(parts.every((part) => part.metadata.partCount === parts.length));
    assert(parts.every((part) => part.metadata.headingPath !== undefined));
  }
  const commonOverlaps = [];
  for (const parts of grouped.values()) {
    parts.sort((left, right) => left.metadata.partIndex - right.metadata.partIndex);
    for (let index = 1; index < parts.length; index += 1) {
      commonOverlaps.push(longestSuffixPrefix(parts[index - 1].pageContent, parts[index].pageContent));
    }
  }

  const largest = [...finalChunks]
    .sort((left, right) => right.pageContent.length - left.pageContent.length)
    .slice(0, 5)
    .map((chunk) => ({
      source: chunk.metadata.source,
      headingPath: chunk.metadata.headingPath,
      chunkIndex: chunk.metadata.chunkIndex,
      partIndex: chunk.metadata.partIndex,
      characters: chunk.pageContent.length,
    }));
  const representativeSources = ["grid-template-columns.mdx", "padding.mdx", "responsive-design.mdx"];
  const representatives = representativeSources
    .map((source) => {
      const chunk = finalChunks.find((candidate) => candidate.metadata.source === source && candidate.metadata.partCount > 1);
      return chunk
        ? {
            source,
            headingPath: chunk.metadata.headingPath,
            chunkIndex: chunk.metadata.chunkIndex,
            partIndex: chunk.metadata.partIndex,
            partCount: chunk.metadata.partCount,
            characters: chunk.pageContent.length,
            preview: chunk.pageContent.slice(0, 120),
          }
        : undefined;
    })
    .filter((example) => example !== undefined);

  context.diagnostic(
    JSON.stringify(
      {
        originalDocumentCount: documents.length,
        headingChunkCount: headingChunks.length,
        oversizedHeadingSections: headingChunks.filter((chunk) => chunk.pageContent.length > 1000).length,
        finalChunkCount: finalChunks.length,
        minimumFinalChunkLength: Math.min(...lengths),
        maximumFinalChunkLength: Math.max(...lengths),
        averageFinalChunkLength: lengths.reduce((sum, length) => sum + length, 0) / lengths.length,
        finalChunksOver1000: lengths.filter((length) => length > 1000).length,
        charactersBefore: headingChunks.reduce((sum, chunk) => sum + chunk.pageContent.length, 0),
        charactersAfter: finalChunks.reduce((sum, chunk) => sum + chunk.pageContent.length, 0),
        sectionsSplitIntoParts: splitSections.length,
        measuredAdjacentSuffixPrefixOverlap: {
          adjacentPartPairs: commonOverlaps.length,
          pairsWithRepeatedBoundaryText: commonOverlaps.filter((length) => length > 0).length,
          minimum: commonOverlaps.length ? Math.min(...commonOverlaps) : 0,
          maximum: commonOverlaps.length ? Math.max(...commonOverlaps) : 0,
          average: commonOverlaps.length
            ? commonOverlaps.reduce((sum, length) => sum + length, 0) / commonOverlaps.length
            : 0,
          distribution: {
            zero: commonOverlaps.filter((length) => length === 0).length,
            oneTo49: commonOverlaps.filter((length) => length >= 1 && length <= 49).length,
            "50To99": commonOverlaps.filter((length) => length >= 50 && length <= 99).length,
            "100To149": commonOverlaps.filter((length) => length >= 100 && length <= 149).length,
            "150OrMore": commonOverlaps.filter((length) => length >= 150).length,
          },
        },
        largest,
        representatives,
      },
      null,
      2,
    ),
  );
});

function longestSuffixPrefix(left, right) {
  const limit = Math.min(left.length, right.length, 1000);
  for (let length = limit; length > 0; length -= 1) {
    if (left.endsWith(right.slice(0, length))) return length;
  }
  return 0;
}
