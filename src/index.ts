import path from "node:path";
import { loadMarkdownFiles } from "./document-loader.js";
import { toDocuments } from "./document-transformer.js";

const docsDir = path.resolve(process.argv[2] ?? "docs");
const previewLength = 200;

try {
  const files = await loadMarkdownFiles(docsDir);
  const documents = toDocuments(files);

  console.log(`Loaded ${documents.length} LangChain Document(s) from ${docsDir}.`);

  if (documents.length === 0) {
    console.log("No Documents to inspect.");
  } else {
    const firstDocument = documents[0];
    const preview = firstDocument.pageContent.slice(0, previewLength);
    const ellipsis = firstDocument.pageContent.length > previewLength ? "..." : "";

    console.log("First Document metadata:", JSON.stringify(firstDocument.metadata));
    console.log("First Document content preview:", `${preview}${ellipsis}`);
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
