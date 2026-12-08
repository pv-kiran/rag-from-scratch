import assert from "node:assert/strict";
import { readFile, readdir } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { Document } from "@langchain/core/documents";
import { splitDocumentsByHeading } from "../dist/document-splitter.js";

function split(pageContent, metadata = { source: "sample.mdx" }) {
  return splitDocumentsByHeading([new Document({ pageContent, metadata })]);
}

function assertReconstructed(original, chunks) {
  assert.equal(chunks.map((chunk) => chunk.pageContent).join(""), original.pageContent);
}

test("splits a single heading and keeps its line in the chunk", () => {
  const content = "# Introduction\nFirst paragraph.\n";
  const chunks = split(content);

  assert.equal(chunks.length, 1);
  assert.equal(chunks[0].pageContent, content);
  assert.deepEqual(chunks[0].metadata.headingPath, ["Introduction"]);
  assert.equal(chunks[0].metadata.chunkIndex, 0);
});

test("splits multiple headings and tracks nested and shallower paths", () => {
  const content = "# Layout\nRoot section.\n### Grid\nGrid section.\n## Flex\nFlex section.\n# Typography\nType section.";
  const chunks = split(content);

  assert.deepEqual(
    chunks.map((chunk) => chunk.metadata.headingPath),
    [["Layout"], ["Layout", "Grid"], ["Layout", "Flex"], ["Typography"]],
  );
  assert.deepEqual(chunks.map((chunk) => chunk.metadata.chunkIndex), [0, 1, 2, 3]);
  assertReconstructed(new Document({ pageContent: content, metadata: { source: "sample.mdx" } }), chunks);
});

test("supports skipped heading levels and clears stale deeper headings", () => {
  const chunks = split("## Layout\nA\n##### Grid\nB\n### Flex\nC\n## Spacing\nD");

  assert.deepEqual(
    chunks.map((chunk) => chunk.metadata.headingPath),
    [["Layout"], ["Layout", "Grid"], ["Layout", "Flex"], ["Spacing"]],
  );
});

test("keeps repeated heading names as separate ordered chunks", () => {
  const chunks = split("## Utilities\nFirst section.\n## Utilities\nSecond section.");

  assert.deepEqual(chunks.map((chunk) => chunk.metadata.headingPath), [["Utilities"], ["Utilities"]]);
  assert.deepEqual(chunks.map((chunk) => chunk.metadata.chunkIndex), [0, 1]);
});

test("does not split at headings inside backtick fences", () => {
  const content = ["# Start", "```md", "## Not a heading", "```", "## End", "Done."].join("\n");
  const chunks = split(content);

  assert.equal(chunks.length, 2);
  assert.equal(chunks[0].pageContent, "# Start\n```md\n## Not a heading\n```\n");
  assert.deepEqual(chunks.map((chunk) => chunk.metadata.headingPath), [["Start"], ["Start", "End"]]);
  assertReconstructed(new Document({ pageContent: content, metadata: { source: "sample.mdx" } }), chunks);
});

test("supports tilde fences and requires a closing run at least as long as the opener", () => {
  const content = ["# Start", "~~~~js", "## Hidden", "~~~", "### Still hidden", "~~~~", "## End", "Done."].join("\r\n");
  const chunks = split(content);

  assert.equal(chunks.length, 2);
  assert.equal(chunks[0].pageContent, "# Start\r\n~~~~js\r\n## Hidden\r\n~~~\r\n### Still hidden\r\n~~~~\r\n");
  assert.deepEqual(chunks.map((chunk) => chunk.metadata.headingPath), [["Start"], ["Start", "End"]]);
  assertReconstructed(new Document({ pageContent: content, metadata: { source: "sample.mdx" } }), chunks);
});

test("treats the rest of an unclosed code fence as code", () => {
  const content = "# Example\n~~~md\n## Hidden\n# Also hidden\n";
  const chunks = split(content);

  assert.equal(chunks.length, 1);
  assert.equal(chunks[0].pageContent, content);
  assert.deepEqual(chunks[0].metadata.headingPath, ["Example"]);
});

test("preserves meaningful content before the first heading", () => {
  const content = "Introductory text.\n\n## Details\nMore text.";
  const chunks = split(content);

  assert.deepEqual(chunks.map((chunk) => chunk.pageContent), ["Introductory text.\n\n", "## Details\nMore text."]);
  assert.deepEqual(chunks.map((chunk) => chunk.metadata.headingPath), [[], ["Details"]]);
  assertReconstructed(new Document({ pageContent: content, metadata: { source: "sample.mdx" } }), chunks);
});

test("attaches a whitespace-only preamble to the first heading chunk", () => {
  const content = " \r\n\t\n## Details\r\nText.";
  const chunks = split(content);

  assert.equal(chunks.length, 1);
  assert.equal(chunks[0].pageContent, content);
  assert.deepEqual(chunks[0].metadata.headingPath, ["Details"]);
});

test("keeps a heading-free nonempty document whole and emits no empty chunks", () => {
  const content = "Plain document text.\r\nSecond line.";
  assert.deepEqual(split(content).map((chunk) => chunk.pageContent), [content]);
  assert.deepEqual(split("").map((chunk) => chunk.pageContent), []);
  assert.deepEqual(split(" \r\n \t").map((chunk) => chunk.pageContent), []);
  assert.deepEqual(splitDocumentsByHeading([]), []);
});

test("preserves Unix and Windows line endings exactly", () => {
  for (const newline of ["\n", "\r\n"]) {
    const content = [`# First`, `one`, `## Second`, `two`, ""].join(newline);
    const original = new Document({ pageContent: content, metadata: { source: "line-endings.mdx" } });
    const chunks = splitDocumentsByHeading([original]);

    assert.equal(chunks.map((chunk) => chunk.pageContent).join(""), content);
    assert.equal(chunks[0].pageContent, `# First${newline}one${newline}`);
    assert.equal(chunks[1].pageContent, `## Second${newline}two${newline}`);
  }
});

test("preserves metadata, prefers its existing title, and does not mutate inputs", () => {
  const originalMetadata = { source: "source.mdx", title: "Provided title", category: "layout" };
  const original = new Document({
    pageContent: 'export const title = "Parsed title";\n## Grid\nContent.',
    metadata: originalMetadata,
  });
  const contentBefore = original.pageContent;
  const metadataBefore = structuredClone(original.metadata);
  const metadataReference = original.metadata;
  const chunks = splitDocumentsByHeading([original]);

  assert.equal(chunks[0].metadata.source, "source.mdx");
  assert.equal(chunks[0].metadata.category, "layout");
  assert.equal(chunks[0].metadata.title, "Provided title");
  assert.equal(original.pageContent, contentBefore);
  assert.strictEqual(original.metadata, metadataReference);
  assert.deepEqual(original.metadata, metadataBefore);
});

test("extracts a simple static MDX title only when title metadata is missing", () => {
  const content = 'import { Example } from "@/components/example";\nexport const title = "Grid guide";\n## Grid\nContent.';
  const chunks = split(content);

  assert.equal(chunks[0].metadata.title, "Grid guide");
  assert.equal(chunks[0].metadata.source, "sample.mdx");
});

test("does not interpret invalid ATX forms as heading boundaries", () => {
  const content = "#No\n####### Too many\n    # Indented code\n## Valid\nText.";
  const chunks = split(content);

  assert.equal(chunks.length, 2);
  assert.equal(chunks[0].pageContent, "#No\n####### Too many\n    # Indented code\n");
  assert.deepEqual(chunks.map((chunk) => chunk.metadata.headingPath), [[], ["Valid"]]);
});

test("creates independent headingPath arrays and resets chunk indexes per Document", () => {
  const inputs = [
    new Document({ pageContent: "## A\nOne\n## B\nTwo", metadata: { source: "one.mdx" } }),
    new Document({ pageContent: "## C\nThree", metadata: { source: "two.mdx" } }),
  ];
  const chunks = splitDocumentsByHeading(inputs);

  assert(chunks.every((chunk) => chunk instanceof Document));
  assert.deepEqual(chunks.map((chunk) => chunk.metadata.chunkIndex), [0, 1, 0]);
  assert.notStrictEqual(chunks[0].metadata.headingPath, chunks[1].metadata.headingPath);
  chunks[0].metadata.headingPath.push("Changed");
  assert.deepEqual(chunks[1].metadata.headingPath, ["B"]);
  assert.deepEqual(inputs[0].metadata, { source: "one.mdx" });
});

test("reconstructs every available ignored Tailwind dataset Document exactly", async (context) => {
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
  const chunks = splitDocumentsByHeading(documents);

  for (const document of documents) {
    const sourceChunks = chunks.filter((chunk) => chunk.metadata.source === document.metadata.source);
    if (document.pageContent.trim().length === 0) {
      assert.equal(sourceChunks.length, 0, `${document.metadata.source} should produce no whitespace-only chunks`);
    } else {
      assert(sourceChunks.length > 0, `${document.metadata.source} should produce at least one chunk`);
      assert.equal(
        sourceChunks.map((chunk) => chunk.pageContent).join(""),
        document.pageContent,
        `${document.metadata.source} must reconstruct exactly`,
      );
    }
  }

  const lengths = chunks.map((chunk) => chunk.pageContent.length);
  const largest = [...chunks]
    .sort((left, right) => right.pageContent.length - left.pageContent.length)
    .slice(0, 5)
    .map((chunk) => ({
      source: chunk.metadata.source,
      headingPath: chunk.metadata.headingPath,
      characters: chunk.pageContent.length,
    }));
  const representativeSources = ["grid-template-columns.mdx", "padding.mdx", "responsive-design.mdx"];
  const representatives = representativeSources
    .map((source) => {
      const chunk = chunks.find(
        (candidate) =>
          candidate.metadata.source === source &&
          candidate.metadata.headingPath.length > 0 &&
          candidate.pageContent.trim().length > 140,
      );
      return chunk
        ? { source, headingPath: chunk.metadata.headingPath, preview: chunk.pageContent.slice(0, 140) }
        : undefined;
    })
    .filter((example) => example !== undefined);

  context.diagnostic(
    JSON.stringify(
      {
        originalDocumentCount: documents.length,
        generatedChunkCount: chunks.length,
        minimumChunkLength: Math.min(...lengths),
        maximumChunkLength: Math.max(...lengths),
        averageChunkLength: lengths.reduce((sum, length) => sum + length, 0) / lengths.length,
        chunksOver1000Characters: lengths.filter((length) => length > 1000).length,
        chunksOver2000Characters: lengths.filter((length) => length > 2000).length,
        largest,
        representatives,
        exactReconstruction: true,
      },
      null,
      2,
    ),
  );
});
