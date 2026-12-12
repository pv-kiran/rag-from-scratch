import { Document } from "@langchain/core/documents";

export interface ContextFormatterOptions {
  readonly maxContextChars?: number;
}

export interface ContextSource {
  readonly id: string;
  readonly documentId?: string;
  readonly source: string;
  readonly title?: string;
  readonly headingPath: readonly string[];
  readonly chunkIndex: number;
  readonly partIndex: number;
  readonly partCount: number;
  readonly retrievalPosition: number;
  readonly pageContent: string;
}

export type ContextExclusionReason = "block-does-not-fit" | "after-prefix-stop";

export interface ContextExclusion {
  readonly retrievalPosition: number;
  readonly source: string;
  readonly chunkIndex: number;
  readonly partIndex: number;
  readonly reason: ContextExclusionReason;
  /** Length of the first block that did not fit, excluding any preceding separator. */
  readonly formattedBlockChars?: number;
}

export interface ContextFormattingStats {
  readonly retrievedDocuments: number;
  readonly includedDocuments: number;
  readonly excludedDocuments: number;
  readonly contextChars: number;
  readonly maxContextChars: number;
  readonly remainingContextChars: number;
  /** True only when a complete next block did not fit. */
  readonly budgetExhausted: boolean;
  readonly exclusions: readonly ContextExclusion[];
}

export interface FormattedContext {
  readonly context: string;
  readonly sources: readonly ContextSource[];
  readonly stats: ContextFormattingStats;
}

export type ContextFormattingErrorCode =
  | "INVALID_INPUT"
  | "INVALID_DOCUMENT"
  | "INVALID_BUDGET"
  | "UNKNOWN_OPTION";

export class ContextFormattingError extends Error {
  constructor(
    readonly code: ContextFormattingErrorCode,
    message: string,
  ) {
    super(message);
    this.name = "ContextFormattingError";
  }
}

const DEFAULT_MAX_CONTEXT_CHARS = 5000;
const BLOCK_SEPARATOR = "\n\n---\n\n";
const ALLOWED_OPTION_KEYS = new Set(["maxContextChars"]);

interface ValidatedDocument {
  readonly pageContent: string;
  readonly documentId?: string;
  readonly source: string;
  readonly title?: string;
  readonly headingPath: readonly string[];
  readonly chunkIndex: number;
  readonly partIndex: number;
  readonly partCount: number;
  readonly retrievalPosition: number;
}

function invalidDocument(position: number, field: string): never {
  throw new ContextFormattingError(
    "INVALID_DOCUMENT",
    `Document at retrieval position ${position} has invalid ${field}.`,
  );
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isSafeNonNegativeInteger(value: unknown): value is number {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
}

function validateOptions(options?: ContextFormatterOptions): number {
  if (options === undefined) return DEFAULT_MAX_CONTEXT_CHARS;
  if (!isRecord(options)) {
    throw new ContextFormattingError("INVALID_INPUT", "Options must be a plain object when supplied.");
  }

  try {
    const prototype = Object.getPrototypeOf(options);
    if (prototype !== Object.prototype && prototype !== null) {
      throw new ContextFormattingError("INVALID_INPUT", "Options must be a plain object when supplied.");
    }
  } catch (error) {
    if (error instanceof ContextFormattingError) throw error;
    throw new ContextFormattingError("INVALID_INPUT", "Options must be a plain object when supplied.");
  }

  for (const key of Reflect.ownKeys(options)) {
    if (typeof key !== "string" || !ALLOWED_OPTION_KEYS.has(key)) {
      throw new ContextFormattingError("UNKNOWN_OPTION", "Options contain an unsupported field.");
    }
  }

  const maxContextChars = options.maxContextChars;
  if (maxContextChars === undefined) return DEFAULT_MAX_CONTEXT_CHARS;
  if (!isSafeNonNegativeInteger(maxContextChars)) {
    throw new ContextFormattingError("INVALID_BUDGET", "maxContextChars must be a non-negative safe integer.");
  }
  return maxContextChars;
}

function validateDocuments(documents: readonly Document[]): ValidatedDocument[] {
  if (!Array.isArray(documents)) {
    throw new ContextFormattingError("INVALID_INPUT", "Documents must be an array.");
  }

  const validated: ValidatedDocument[] = [];
  for (let position = 0; position < documents.length; position += 1) {
    if (!(position in documents)) invalidDocument(position, "array entry");
    const document: unknown = documents[position];
    if (!(document instanceof Document)) invalidDocument(position, "Document instance");

    const pageContent: unknown = document.pageContent;
    if (typeof pageContent !== "string" || pageContent.trim().length === 0) {
      invalidDocument(position, "pageContent");
    }

    const metadata: unknown = document.metadata;
    if (!isRecord(metadata)) invalidDocument(position, "metadata");

    const source: unknown = metadata.source;
    if (typeof source !== "string" || source.trim().length === 0) invalidDocument(position, "metadata.source");

    const headingPath: unknown = metadata.headingPath;
    if (!Array.isArray(headingPath) || !headingPath.every((item: unknown) => typeof item === "string")) {
      invalidDocument(position, "metadata.headingPath");
    }

    const chunkIndex: unknown = metadata.chunkIndex;
    if (!isSafeNonNegativeInteger(chunkIndex)) invalidDocument(position, "metadata.chunkIndex");

    const partIndex: unknown = metadata.partIndex;
    if (!isSafeNonNegativeInteger(partIndex)) invalidDocument(position, "metadata.partIndex");

    const partCount: unknown = metadata.partCount;
    if (typeof partCount !== "number" || !Number.isSafeInteger(partCount) || partCount <= 0 || partIndex >= partCount) {
      invalidDocument(position, "metadata.partCount");
    }

    const title: unknown = metadata.title;
    if (title !== undefined && typeof title !== "string") invalidDocument(position, "metadata.title");

    const documentId: unknown = document.id;
    if (documentId !== undefined && typeof documentId !== "string") invalidDocument(position, "id");

    validated.push({
      pageContent,
      ...(documentId === undefined ? {} : { documentId }),
      source,
      ...(title === undefined ? {} : { title }),
      headingPath: [...headingPath],
      chunkIndex,
      partIndex,
      partCount,
      retrievalPosition: position,
    });
  }
  return validated;
}

function formatBlock(id: string, document: ValidatedDocument): string {
  const titleLine = document.title === undefined ? "" : `Title: ${JSON.stringify(document.title)}\n`;
  return `[Source ${id}]\nFile: ${JSON.stringify(document.source)}\n${titleLine}Section: ${JSON.stringify(document.headingPath)}\n\n${document.pageContent}`;
}

function exclusion(document: ValidatedDocument, reason: ContextExclusionReason, formattedBlockChars?: number): ContextExclusion {
  return {
    retrievalPosition: document.retrievalPosition,
    source: document.source,
    chunkIndex: document.chunkIndex,
    partIndex: document.partIndex,
    reason,
    ...(formattedBlockChars === undefined ? {} : { formattedBlockChars }),
  };
}

/** Formats validated retrieved chunks into a readable, character-budgeted context. */
export function formatContext(
  documents: readonly Document[],
  options?: ContextFormatterOptions,
): FormattedContext {
  const maxContextChars = validateOptions(options);
  const validatedDocuments = validateDocuments(documents);
  const blocks: string[] = [];
  const sources: ContextSource[] = [];
  const exclusions: ContextExclusion[] = [];
  let contextChars = 0;
  let budgetExhausted = false;

  for (let position = 0; position < validatedDocuments.length; position += 1) {
    const document = validatedDocuments[position]!;
    const nextId = `S${sources.length + 1}`;
    const block = formatBlock(nextId, document);
    const addedChars = block.length + (blocks.length === 0 ? 0 : BLOCK_SEPARATOR.length);

    if (contextChars + addedChars > maxContextChars) {
      budgetExhausted = true;
      exclusions.push(exclusion(document, "block-does-not-fit", block.length));
      for (let later = position + 1; later < validatedDocuments.length; later += 1) {
        exclusions.push(exclusion(validatedDocuments[later]!, "after-prefix-stop"));
      }
      break;
    }

    blocks.push(block);
    contextChars += addedChars;
    sources.push({
      id: nextId,
      ...(document.documentId === undefined ? {} : { documentId: document.documentId }),
      source: document.source,
      ...(document.title === undefined ? {} : { title: document.title }),
      headingPath: [...document.headingPath],
      chunkIndex: document.chunkIndex,
      partIndex: document.partIndex,
      partCount: document.partCount,
      retrievalPosition: document.retrievalPosition,
      pageContent: document.pageContent,
    });
  }

  const context = blocks.join(BLOCK_SEPARATOR);
  if (context.length > maxContextChars) {
    throw new Error("Context formatter exceeded its validated character budget.");
  }

  return {
    context,
    sources,
    stats: {
      retrievedDocuments: documents.length,
      includedDocuments: sources.length,
      excludedDocuments: exclusions.length,
      contextChars: context.length,
      maxContextChars,
      remainingContextChars: maxContextChars - context.length,
      budgetExhausted,
      exclusions,
    },
  };
}
