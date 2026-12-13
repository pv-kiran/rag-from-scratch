import assert from "node:assert/strict";
import test from "node:test";
import { runContextFormattingExperiment } from "../dist/experiments/context-formatting-experiment.js";

const QUESTION = "How do I create a responsive grid layout with appropriate spacing?";
const EXPECTED_SIMILARITY_IDS = [
  "grid-layout.md#Defining a grid container:0:0",
  "grid-layout.md#Choosing track sizes:1:0",
  "grid-layout.md#Placing items across tracks:2:0",
];
const EXPECTED_MMR_IDS = [
  "grid-layout.md#Defining a grid container:0:0",
  "responsive-layout.md#Starting with a narrow viewport:0:0",
  "responsive-layout.md#Adapting columns at larger widths:2:0",
];
const SEPARATOR = "\n\n---\n\n";

test("offline retrieval-to-context integration preserves similarity and MMR order under the approved budget", async () => {
  const result = await runContextFormattingExperiment();
  const integration = result.integration;
  assert.deepEqual(integration.ingestionStats, {
    loadedFileCount: 4,
    sourceDocumentCount: 4,
    headingSectionCount: 12,
    finalChunkCount: 12,
    embeddedDocumentCount: 12,
    submittedVectorCount: 12,
  });
  assert.deepEqual(integration.similarityOrder, EXPECTED_SIMILARITY_IDS);
  assert.deepEqual(integration.mmrOrder, EXPECTED_MMR_IDS);
  assert.deepEqual(integration.constrainedSourceIds, ["S1", "S2"]);
  assert.equal(integration.constrainedStats.contextChars, 1816);
  assert.equal(integration.constrainedStats.maxContextChars, 1900);
  assert.equal(integration.constrainedStats.remainingContextChars, 84);
  assert.equal(integration.constrainedStats.includedDocuments, 2);
  assert.equal(integration.constrainedStats.excludedDocuments, 1);
  assert.equal(integration.constrainedStats.exclusions[0].reason, "block-does-not-fit");
  assert.equal(integration.constrainedStats.exclusions[0].formattedBlockChars, 895);
  assert.equal(integration.allSimilarityBlocksLength, 2718);
  assert.ok(integration.constrainedContext.startsWith('[Source S1]\nFile: "grid-layout.md"\nSection: ["Defining a grid container"]'));
  assert.ok(integration.constrainedContext.includes('grid-template-columns: repeat(3, minmax(0, 1fr));'));
  assert.ok(integration.constrainedContext.includes('Tailwind CSS use `grid-cols-3`.'));
  assert.equal(integration.constrainedContext.split(SEPARATOR).length, 2);
  assert.equal(integration.constrainedContext.includes('An item can occupy one cell or span several rows and columns.'), false);
  assert.deepEqual(integration.similaritySources.map(({ id, source, headingPath, chunkIndex, partIndex, partCount, retrievalPosition }) => ({
    id, source, headingPath, chunkIndex, partIndex, partCount, retrievalPosition,
  })), [
    { id: "S1", source: "grid-layout.md", headingPath: ["Defining a grid container"], chunkIndex: 0, partIndex: 0, partCount: 1, retrievalPosition: 0 },
    { id: "S2", source: "grid-layout.md", headingPath: ["Choosing track sizes"], chunkIndex: 1, partIndex: 0, partCount: 1, retrievalPosition: 1 },
    { id: "S3", source: "grid-layout.md", headingPath: ["Placing items across tracks"], chunkIndex: 2, partIndex: 0, partCount: 1, retrievalPosition: 2 },
  ]);
  assert.deepEqual(integration.mmrSources.map(({ id, source, retrievalPosition }) => [id, source, retrievalPosition]), [
    ["S1", "grid-layout.md", 0],
    ["S2", "responsive-layout.md", 1],
    ["S3", "responsive-layout.md", 2],
  ]);
  assert.equal(integration.ingestionStats.embeddedDocumentCount, 12);
  assert.equal(integration.documentEmbeddingCallsDuringRetrievalAndFormatting, 0);
  assert.equal(integration.queryProviderCalls, 2);
  assert.equal(integration.queryCallsPerRetrieverInvocation, 1);
  assert.equal(integration.independentlyVerifiedStoredRecords, 12);
  assert.equal(integration.documentsAndStoreUnchanged, true);
  assert.equal(integration.sourceHeadingPathCopied, true);
});

test("ChatPromptTemplate receives exact context and question while source map remains application data", async () => {
  const integration = (await runContextFormattingExperiment()).integration;
  assert.equal(
    integration.promptHuman,
    `Context:\n${integration.constrainedContext}\n\nQuestion:\n${QUESTION}`,
  );
  assert.equal(integration.promptHuman.includes("[Source S1]"), true);
  assert.equal(integration.promptSystem, "You are a documentation assistant. Answer using only the supplied context. If the answer is not available in the context, say that you could not find it in the documentation.");
  assert.equal(integration.emptyContextPrompt, `Context:\n\n\nQuestion:\n${QUESTION}`);
  assert.equal(integration.literalBraceContextPreserved, true);
  assert.ok(integration.literalBracePrompt.includes("Literal {columns} and {{rows}} remain context text."));
  assert.equal(integration.sourceMappingKeptOutsidePrompt, true);
  assert.ok(integration.similaritySources.length > 0);
  assert.equal(integration.promptHuman.includes("Answer:"), false);
});
