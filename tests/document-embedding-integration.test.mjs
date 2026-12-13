import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { DocumentEmbeddingServiceError, embedDocumentsInBatches } from "../dist/document-embedding-service.js";
import {
  assertExactFileList,
  createDeterministicFakeProvider,
  deterministicFourDimensionalVector,
  listRelativeFiles,
  prepareDocumentChunks,
} from "../dist/experiments/document-embedding-integration.js";
import { validateLiveArguments } from "../dist/experiments/document-embedding-live.js";

const fixtureDirectory = fileURLToPath(new URL("./fixtures/synthetic-layout-docs/", import.meta.url));
const expectedFixtureFiles = [
  "flex-layout.md",
  "grid-layout.md",
  "responsive-layout.md",
  "typography.md",
];

test("synthetic Markdown passes through the existing pipeline as twelve meaningful chunks", async () => {
  const actualFiles = await listRelativeFiles(fixtureDirectory);
  assertExactFileList(actualFiles, expectedFixtureFiles, "Synthetic fixture");

  const prepared = await prepareDocumentChunks(fixtureDirectory);

  assert.equal(prepared.files.length, 4);
  assert.equal(prepared.documents.length, 4);
  assert.equal(prepared.headingChunks.length, 12);
  assert.equal(prepared.chunks.length, 12);
  assert.ok(prepared.chunks.every((chunk) => chunk.pageContent.trim().length > 0));
  assert.ok(prepared.chunks.every((chunk) => chunk.metadata.source && chunk.metadata.headingPath?.length > 0));
  assert.ok(
    prepared.chunks.every((chunk) =>
      chunk.pageContent.split(/\r?\n/).some((line) => line.trim() && !/^ {0,3}#{1,6}\s/.test(line)),
    ),
  );
});

test("original Tailwind-focused fixtures contain retrievable syntax and preserve complete example fences", async () => {
  const prepared = await prepareDocumentChunks(fixtureDirectory);
  const bySource = new Map();
  for (const chunk of prepared.chunks) {
    bySource.set(chunk.metadata.source, [...(bySource.get(chunk.metadata.source) ?? []), chunk.pageContent]);
  }
  for (const [source, chunks] of bySource) bySource.set(source, chunks.join("\n\n"));
  const grid = bySource.get("grid-layout.md");
  const flex = bySource.get("flex-layout.md");
  const responsive = bySource.get("responsive-layout.md");
  const typography = bySource.get("typography.md");
  assert.match(grid, /grid-template-columns: repeat\(3, minmax\(0, 1fr\)\)/);
  assert.match(grid, /grid-cols-3/);
  assert.match(grid, /col-span-2/);
  assert.match(grid, /place-items-center/);
  assert.match(flex, /items-center justify-center/);
  assert.match(flex, /flex-wrap/);
  assert.match(flex, /flex-1/);
  assert.match(responsive, /grid-cols-1 sm:grid-cols-2 lg:grid-cols-3/);
  assert.match(responsive, /gap-4 md:gap-6/);
  assert.match(typography, /text-3xl md:text-5xl/);
  assert.match(typography, /leading-relaxed/);
  assert.ok(prepared.chunks.every((chunk) => (chunk.pageContent.match(/^```/gm) ?? []).length % 2 === 0));
});

test("fake vectors are deterministic and the offline integration preserves all associations and progress", async () => {
  const prepared = await prepareDocumentChunks(fixtureDirectory);
  const provider = createDeterministicFakeProvider();
  const progress = [];
  const result = await embedDocumentsInBatches(prepared.chunks, provider, {
    expectedDimensions: 4,
    batchSize: 5,
    onProgress: (event) => progress.push(event),
  });

  assert.deepEqual(deterministicFourDimensionalVector("same input"), deterministicFourDimensionalVector("same input"));
  assert.deepEqual(provider.batchSizes, [5, 5, 2]);
  assert.equal(provider.submittedDocuments, 12);
  assert.deepEqual(progress.map((event) => [event.completedDocuments, event.completedBatches]), [[5, 1], [10, 2], [12, 3]]);
  assert.equal(result.length, 12);

  result.forEach((item, index) => {
    const original = prepared.chunks[index];
    assert.ok(original);
    assert.equal(item.document, original);
    assert.equal(item.document.metadata, original.metadata);
    assert.equal(item.document.pageContent, original.pageContent);
    assert.deepEqual(item.embedding, deterministicFourDimensionalVector(original.pageContent));
  });
});

test("fixture allowlist rejects missing or unexpected files and live mode rejects arguments", () => {
  assert.doesNotThrow(() => assertExactFileList(expectedFixtureFiles, expectedFixtureFiles, "Synthetic fixture"));
  assert.throws(
    () => assertExactFileList([...expectedFixtureFiles, "unexpected.txt"], expectedFixtureFiles, "Synthetic fixture"),
    /did not match its expected manifest/,
  );
  assert.throws(
    () => assertExactFileList(expectedFixtureFiles.slice(1), expectedFixtureFiles, "Synthetic fixture"),
    /did not match its expected manifest/,
  );
  assert.doesNotThrow(() => validateLiveArguments([]));
  assert.throws(() => validateLiveArguments(["docs/tailwind-v4"]), /does not accept command-line arguments/);
});

test("offline entry point does not import or initialize the Gemini client", async () => {
  const sourcePath = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../src/experiments/document-embedding-offline.ts");
  const source = await readFile(sourcePath, "utf8");

  assert.doesNotMatch(source, /@langchain\/google-genai|createGoogleEmbeddings/);
  assert.doesNotMatch(source, /process\.env\.GOOGLE_API_KEY/);
});

test("fake embedding validation failures remain service errors without provider content", async () => {
  const prepared = await prepareDocumentChunks(fixtureDirectory);
  const invalidProvider = {
    async embedDocuments(texts) {
      return texts.map(() => [0, 0, 0, 0]);
    },
  };

  await assert.rejects(
    embedDocumentsInBatches(prepared.chunks.slice(0, 2), invalidProvider, { batchSize: 2, expectedDimensions: 4 }),
    (error) => error instanceof DocumentEmbeddingServiceError && error.category === "invalid-provider-response",
  );
});
