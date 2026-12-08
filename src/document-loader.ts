import { readdir, readFile } from "node:fs/promises";
import path from "node:path";

export interface LoadedFile {
  path: string;
  content: string;
}

/** Recursively loads Markdown and MDX files, sorted by path relative to docsDir. */
export async function loadMarkdownFiles(docsDir: string): Promise<LoadedFile[]> {
  const root = path.resolve(docsDir);
  const filePaths = await findMarkdownFiles(root);
  filePaths.sort((a, b) => a.localeCompare(b));

  return Promise.all(
    filePaths.map(async (filePath) => ({
      path: path.relative(root, filePath).split(path.sep).join("/"),
      content: await readFile(filePath, "utf8"),
    })),
  );
}

async function findMarkdownFiles(directory: string): Promise<string[]> {
  const entries = await readdir(directory, { withFileTypes: true });
  const files: string[] = [];

  for (const entry of entries) {
    const entryPath = path.join(directory, entry.name);

    if (entry.isDirectory()) {
      files.push(...(await findMarkdownFiles(entryPath)));
    } else if (entry.isFile() && /\.mdx?$/i.test(entry.name)) {
      files.push(entryPath);
    }
  }

  return files;
}
