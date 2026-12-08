import path from "node:path";
import { loadMarkdownFiles } from "./document-loader.js";

const docsDir = path.resolve(process.argv[2] ?? "docs");

try {
  const documents = await loadMarkdownFiles(docsDir);

  console.log(`Loaded ${documents.length} file(s) from ${docsDir}.`);

  if (documents.length === 0) {
    console.log("No Markdown or MDX files found.");
  } else {
    console.log("First 10 files:");
    for (const document of documents.slice(0, 10)) {
      console.log(`${document.path}: ${document.content.length} characters`);
    }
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
