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
      writeLine(output, `[${citation.id}] ${citation.source} — ${heading}`);
    }
  }
  writeLine(output);
}

/** Runs an import-safe interactive loop; initialization and each question are injectable for offline tests. */
export async function runAskCli(options: AskCliOptions): Promise<boolean> {
  writeLine(options.output, "Dataset: four approved synthetic documentation files (flex, grid, responsive layout, typography). The local Tailwind corpus is not used.");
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
        displayAnswer(options.output, await service.ask(line));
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
