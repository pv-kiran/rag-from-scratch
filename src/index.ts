import path from "node:path";
import { loadMarkdownFiles } from "./document-loader.js";
import { splitOversizedDocuments } from "./recursive-splitter.js";
import { splitDocumentsByHeading } from "./document-splitter.js";
import { toDocuments } from "./document-transformer.js";

const docsDir = path.resolve(process.argv[2] ?? "docs");
const previewLength = 200;

try {
  const files = await loadMarkdownFiles(docsDir);
  const documents = toDocuments(files);
  const headingChunks = splitDocumentsByHeading(documents);
  const chunks = await splitOversizedDocuments(headingChunks);

  console.log(`Loaded ${files.length} file(s) and created ${documents.length} LangChain Document(s) from ${docsDir}.`);
  console.log(`Created ${headingChunks.length} heading chunk(s).`);
  console.log(`Created ${chunks.length} final chunk(s) using chunkSize 1000 and chunkOverlap 150.`);

  if (chunks.length === 0) {
    console.log("No chunks to inspect.");
  } else {
    const firstChunk = chunks[0];
    const preview = firstChunk.pageContent.slice(0, previewLength);
    const ellipsis = firstChunk.pageContent.length > previewLength ? "..." : "";

    console.log("First chunk metadata:", JSON.stringify(firstChunk.metadata));
    console.log("First chunk content preview:", `${preview}${ellipsis}`);
  }
} catch (error) {
  if (isMissingDirectoryError(error)) {
    console.error(`Docs directory does not exist: ${docsDir}`);
    process.exitCode = 1;
  } else {
    throw error;
  }
}

function isMissingDirectoryError(error: unknown): error is NodeJS.ErrnoException {
  return error instanceof Error && "code" in error && error.code === "ENOENT";
}
