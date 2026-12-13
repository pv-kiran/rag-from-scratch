import { createInterface } from "node:readline";
import type { Readable, Writable } from "node:stream";
import { ChatModelConfigurationError } from "./chat-model.js";
import { RagServiceError, type RagAnswer } from "./rag-service.js";

export interface AskService {
  ask(question: string): Promise<RagAnswer>;
}

export interface AskCliOptions {
  input: Readable;
  output: Writable;
  initialize: () => Promise<AskService>;
  datasetLabel?: string;
  debug?: boolean;
}

function writeLine(output: Writable, text = ""): void {
  output.write(`${text}\n`);
}

function questionErrorMessage(error: unknown): string {
  if (error instanceof RagServiceError) {
    return error.message;
  }
  return "The question could not be answered because an application or provider error occurred.";
}

function startupErrorMessage(error: unknown): string {
  if (error instanceof ChatModelConfigurationError) return error.message;
  if (error instanceof Error && error.message === "GOOGLE_API_KEY is not configured. Add it to your local .env file.") return error.message;
  return "The synthetic knowledge base could not be initialized. Check the local dataset and provider configuration.";
}

function displayAnswer(output: Writable, result: RagAnswer): void {
  writeLine(output, "Assistant:");
  writeLine(output, result.answer);
  if (result.citations.length > 0) {
    writeLine(output);
    writeLine(output, "Sources:");
    for (const citation of result.citations) {
      const heading = citation.headingPath.length > 0 ? citation.headingPath.join(" / ") : "Document preamble";
      writeLine(output, `[${citation.id}] ${citation.source} — ${heading}${citation.url === undefined ? "" : ` — ${citation.url}`}`);
    }
  }
  if (result.debug !== undefined) {
    writeLine(output);
    writeLine(output, "Debug:");
    writeLine(output, `Retrieved ${result.debug.retrieved.length} chunks in ${result.debug.retrievalDurationMs.toFixed(1)} ms.`);
    for (const item of result.debug.retrieved) {
      const heading = item.headingPath.length > 0 ? item.headingPath.join(" / ") : "Document preamble";
      const score = item.similarity === undefined ? "" : ` (similarity ${item.similarity.toFixed(4)})`;
      writeLine(output, `  R${item.position + 1} ${item.source} — ${heading}${score}`);
    }
    writeLine(output, "Included context blocks:");
    for (const item of result.debug.included) {
      const heading = item.headingPath.length > 0 ? item.headingPath.join(" / ") : "Document preamble";
      writeLine(output, `  [${item.id}] R${item.retrievalPosition + 1} ${item.source} — ${heading}`);
    }
    writeLine(output, `Context: ${result.stats.includedDocuments} included, ${result.stats.excludedDocuments} excluded; ${result.stats.contextChars}/${result.stats.maxContextChars} UTF-16 code units used (${result.stats.remainingContextChars} remaining).`);
    for (const exclusion of result.stats.exclusions) {
      writeLine(output, `  Excluded R${exclusion.retrievalPosition + 1} ${exclusion.source}: ${exclusion.reason}${exclusion.formattedBlockChars === undefined ? "" : ` (${exclusion.formattedBlockChars} block code units, separator excluded)`}`);
    }
    writeLine(output, `Generation: ${result.debug.generationDurationMs === undefined ? "skipped" : `${result.debug.generationDurationMs.toFixed(1)} ms`}.`);
  }
  writeLine(output);
}

/** Runs an import-safe interactive loop; initialization and each question are injectable for offline tests. */
export async function runAskCli(options: AskCliOptions): Promise<boolean> {
  writeLine(options.output, `Dataset: ${options.datasetLabel ?? "Four approved synthetic layout/typography files"}.`);
  writeLine(options.output, "Initializing the knowledge base...");

  let service: AskService;
  try {
    service = await options.initialize();
  } catch (error) {
    writeLine(options.output, `Startup failed: ${startupErrorMessage(error)}`);
    return false;
  }

  writeLine(options.output, "Knowledge base ready.");
  writeLine(options.output, "Enter a question, or type exit/quit to leave.");
  options.output.write("You: ");
  const readline = createInterface({ input: options.input, crlfDelay: Infinity, terminal: false });

  try {
    for await (const line of readline) {
      const command = line.trim();
      if (command.toLowerCase() === "exit" || command.toLowerCase() === "quit") {
        break;
      }
      if (command.length === 0) {
        writeLine(options.output, "Please enter a question.");
        options.output.write("You: ");
        continue;
      }

      try {
        const answer = await service.ask(line);
        displayAnswer(options.output, options.debug ? answer : { ...answer, debug: undefined });
      } catch (error) {
        writeLine(options.output, `Request failed: ${questionErrorMessage(error)}`);
        writeLine(options.output);
      }
      options.output.write("You: ");
    }
  } finally {
    readline.close();
  }
  writeLine(options.output, "Goodbye.");
  return true;
}
