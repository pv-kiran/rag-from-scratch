import { Document } from "@langchain/core/documents";

interface ContentLine {
  start: number;
  text: string;
  inFence: boolean;
  heading?: Heading;
}

interface Heading {
  level: number;
  text: string;
}

interface Fence {
  marker: "`" | "~";
  length: number;
}

/** Splits Documents at Markdown ATX headings while preserving their original text. */
export function splitDocumentsByHeading(documents: readonly Document[]): Document[] {
  const chunks: Document[] = [];

  for (const document of documents) {
    const lines = scanLines(document.pageContent);
    const headings = lines.flatMap((line, index) =>
      line.heading ? [{ start: line.start, lineIndex: index, heading: line.heading }] : [],
    );
    const title = document.metadata.title == null ? extractMdxTitle(lines, headings[0]?.lineIndex) : undefined;
    let chunkIndex = 0;

    const addChunk = (start: number, end: number, headingPath: string[]) => {
      const pageContent = document.pageContent.slice(start, end);
      if (pageContent.trim().length === 0) return;

      const metadata = {
        ...document.metadata,
        ...(title === undefined ? {} : { title }),
        headingPath: [...headingPath],
        chunkIndex,
      };

      chunks.push(new Document({ pageContent, metadata }));
      chunkIndex += 1;
    };

    if (headings.length === 0) {
      addChunk(0, document.pageContent.length, []);
      continue;
    }

    const firstHeading = headings[0];
    const hasMeaningfulPreamble = document.pageContent.slice(0, firstHeading.start).trim().length > 0;
    if (hasMeaningfulPreamble) addChunk(0, firstHeading.start, []);

    const headingStack: Array<string | undefined> = [];
    for (let index = 0; index < headings.length; index += 1) {
      const current = headings[index];
      const next = headings[index + 1];

      headingStack.length = current.heading.level - 1;
      headingStack[current.heading.level - 1] = current.heading.text;

      const start = index === 0 && !hasMeaningfulPreamble ? 0 : current.start;
      addChunk(start, next?.start ?? document.pageContent.length, headingStack.filter(isHeadingText));
    }
  }

  return chunks;
}

function scanLines(content: string): ContentLine[] {
  const lines: ContentLine[] = [];
  let start = 0;
  let fence: Fence | undefined;

  while (start < content.length) {
    let lineEnd = start;
    while (lineEnd < content.length && content[lineEnd] !== "\r" && content[lineEnd] !== "\n") {
      lineEnd += 1;
    }

    let end = lineEnd;
    if (content[lineEnd] === "\r" && content[lineEnd + 1] === "\n") {
      end += 2;
    } else if (lineEnd < content.length) {
      end += 1;
    }

    const line: ContentLine = {
      start,
      text: content.slice(start, lineEnd),
      inFence: false,
    };
    lines.push(line);

    if (fence) {
      line.inFence = true;
      if (isClosingFence(line.text, fence)) fence = undefined;
    } else {
      const openingFence = findOpeningFence(line.text);
      if (openingFence) {
        line.inFence = true;
        fence = openingFence;
      } else {
        line.heading = parseAtxHeading(line.text);
      }
    }

    start = end;
  }

  return lines;
}

function findOpeningFence(line: string): Fence | undefined {
  const match = /^ {0,3}(`{3,}|~{3,})(.*)$/.exec(line);
  if (!match) return undefined;

  const run = match[1];
  const marker = run[0] as Fence["marker"];
  if (marker === "`" && match[2].includes("`")) return undefined;

  return { marker, length: run.length };
}

function isClosingFence(line: string, fence: Fence): boolean {
  const match = /^ {0,3}(`+|~+)[ \t]*$/.exec(line);
  return match !== null && match[1][0] === fence.marker && match[1].length >= fence.length;
}

function parseAtxHeading(line: string): Heading | undefined {
  const match = /^ {0,3}(#{1,6})(?:[ \t]+(.*)|[ \t]*)$/.exec(line);
  if (!match) return undefined;

  const text = (match[2] ?? "").replace(/[ \t]+#+[ \t]*$/, "").trim();
  return { level: match[1].length, text };
}

function extractMdxTitle(lines: ContentLine[], firstHeadingIndex: number | undefined): string | undefined {
  const preambleLines = lines.slice(0, firstHeadingIndex ?? lines.length);

  for (const line of preambleLines) {
    if (line.inFence) continue;

    const match = /^ {0,3}export\s+const\s+title\s*=\s*(?:"([^"\r\n]*)"|'([^'\r\n]*)')\s*;?\s*$/.exec(
      line.text,
    );
    if (match) return match[1] ?? match[2];
  }

  return undefined;
}

function isHeadingText(text: string | undefined): text is string {
  return text !== undefined;
}
