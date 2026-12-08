import { Document } from "@langchain/core/documents";
import type { LoadedFile } from "./document-loader.js";

/** Converts raw loaded files into LangChain Documents without changing the inputs. */
export function toDocuments(files: readonly LoadedFile[]): Document[] {
  return files.map(
    (file) =>
      new Document({
        pageContent: file.content,
        metadata: { source: file.path },
      }),
  );
}
