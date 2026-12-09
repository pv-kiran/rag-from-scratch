import { pathToFileURL } from "node:url";
import { AIMessage, AIMessageChunk, HumanMessage, SystemMessage } from "@langchain/core/messages";
import type { BaseLanguageModelInput } from "@langchain/core/language_models/base";
import type { RunnableConfig } from "@langchain/core/runnables";
import { ChatModelConfigurationError, createChatModel } from "../chat-model.js";

export function createFixedChatScenarios() {
  return [
    {
      id: "basic-generation",
      messages: [
        new SystemMessage("You are a concise technical assistant."),
        new HumanMessage("In one sentence, what does CSS Grid help a developer arrange?"),
      ],
    },
    {
      id: "follow-up-without-history",
      messages: [new HumanMessage("What programming language did I say was my favorite?")],
    },
    {
      id: "follow-up-with-explicit-history",
      messages: [
        new HumanMessage("My favorite programming language is TypeScript."),
        new AIMessage("TypeScript is a useful choice."),
        new HumanMessage("What programming language did I say was my favorite?"),
      ],
    },
  ] as const;
}

export const CHAT_LIVE_DEADLINE_MS = 30_000;
export const CHAT_LIVE_MODEL = "gemini-3.5-flash-lite";
const ALLOWED_FINISH_REASONS = new Set(["STOP", "MAX_TOKENS", "SAFETY", "RECITATION", "OTHER", "BLOCKLIST", "PROHIBITED_CONTENT"]);

export type LiveErrorCategory = "configuration" | "authentication" | "permission" | "rate-limit-or-quota" | "invalid-request" | "provider-unavailable" | "network" | "timeout-or-cancellation" | "unknown";

export interface LiveChatModel {
  invoke(input: BaseLanguageModelInput, options?: RunnableConfig): Promise<AIMessage | AIMessageChunk>;
}

export interface LiveInvocationSummary {
  scenarioId: string;
  configuredModel: string;
  text: string;
  runtimeClass: string;
  isAIMessage: boolean;
  isAIMessageChunk: boolean;
  contentKind: "string" | "structured-array" | "other";
  contentBlockTypes: string[];
  inputTokens: number | null;
  outputTokens: number | null;
  totalTokens: number | null;
  thinkingTokens: number | null;
  modelVersion: string | null;
  finishReason: string | null;
  elapsedMs: number;
  truncated: boolean | null;
  emptyResponse: boolean;
}

export interface LiveChatExecutionResult {
  successes: LiveInvocationSummary[];
  counters: { attempted: number; fulfilled: number; rejected: number };
  completedScenarios: string[];
  notAttemptedScenarios: string[];
  elapsedMs: number;
}

export interface LiveChatFailure {
  scenarioId: string;
  category: LiveErrorCategory;
  httpStatus: number | null;
  elapsedMs: number;
  counters: { attempted: number; fulfilled: number; rejected: number };
  completedScenarios: string[];
  notAttemptedScenarios: string[];
}

export class LiveChatExperimentError extends Error {
  constructor(readonly diagnostic: LiveChatFailure) {
    super("Live chat experiment failed.");
    this.name = "LiveChatExperimentError";
  }
}

function validHttpStatus(value: unknown): number | null {
  return typeof value === "number" && Number.isInteger(value) && value >= 100 && value <= 599 ? value : null;
}

function structuredHttpStatus(error: unknown): number | null {
  if (typeof error !== "object" || error === null) return null;
  try {
    const candidate = error as { status?: unknown; statusCode?: unknown; response?: { status?: unknown } };
    return validHttpStatus(candidate.status) ?? validHttpStatus(candidate.statusCode) ?? validHttpStatus(candidate.response?.status);
  } catch {
    return null;
  }
}

export function classifyLiveChatError(error: unknown): { category: LiveErrorCategory; httpStatus: number | null } {
  if (error instanceof ChatModelConfigurationError) return { category: "configuration", httpStatus: null };
  const status = structuredHttpStatus(error);
  if (status !== null) {
    if (status === 401) return { category: "authentication", httpStatus: status };
    if (status === 403) return { category: "permission", httpStatus: status };
    if (status === 408) return { category: "timeout-or-cancellation", httpStatus: status };
    if (status === 429) return { category: "rate-limit-or-quota", httpStatus: status };
    if (status >= 400 && status < 500) return { category: "invalid-request", httpStatus: status };
    if (status >= 500) return { category: "provider-unavailable", httpStatus: status };
  }
  if (typeof error === "object" && error !== null) {
    try {
      const candidate = error as { name?: unknown; code?: unknown };
      if (candidate.name === "AbortError" || candidate.name === "TimeoutError") return { category: "timeout-or-cancellation", httpStatus: null };
      if (typeof candidate.code === "string" && ["ECONNRESET", "ECONNREFUSED", "ENOTFOUND", "ETIMEDOUT", "EAI_AGAIN"].includes(candidate.code)) {
        return { category: "network", httpStatus: null };
      }
    } catch {
      return { category: "unknown", httpStatus: null };
    }
  }
  return { category: "unknown", httpStatus: null };
}

function safeCount(value: unknown): number | null {
  return typeof value === "number" && Number.isSafeInteger(value) && value >= 0 ? value : null;
}

function safeContentBlockTypes(message: AIMessage | AIMessageChunk): string[] {
  return message.contentBlocks.flatMap((block) => {
    if (typeof block !== "object" || block === null || typeof block.type !== "string") return [];
    return [block.type.slice(0, 40)];
  });
}

export function inspectLiveResponse(scenarioId: string, message: AIMessage | AIMessageChunk, elapsedMs: number): LiveInvocationSummary {
  const usage = message.usage_metadata;
  const details = usage?.output_token_details;
  const version = message.response_metadata?.model_version;
  const finish = message.response_metadata?.finish_reason;
  return {
    scenarioId,
    configuredModel: CHAT_LIVE_MODEL,
    text: message.text,
    runtimeClass: message.constructor.name,
    isAIMessage: AIMessage.isInstance(message),
    isAIMessageChunk: AIMessageChunk.isInstance(message),
    contentKind: typeof message.content === "string" ? "string" : Array.isArray(message.content) ? "structured-array" : "other",
    contentBlockTypes: safeContentBlockTypes(message),
    inputTokens: safeCount(usage?.input_tokens),
    outputTokens: safeCount(usage?.output_tokens),
    totalTokens: safeCount(usage?.total_tokens),
    thinkingTokens: typeof details === "object" && details !== null ? safeCount((details as { reasoning?: unknown }).reasoning) : null,
    modelVersion: version === CHAT_LIVE_MODEL ? version : null,
    finishReason: typeof finish === "string" && ALLOWED_FINISH_REASONS.has(finish) ? finish : null,
    elapsedMs: Number.isFinite(elapsedMs) ? Math.max(0, elapsedMs) : 0,
    truncated: finish === undefined && message.response_metadata?.normalized_finish_reason === undefined
      ? null
      : finish === "MAX_TOKENS" || finish === "max_tokens" || message.response_metadata?.normalized_finish_reason === "length",
    emptyResponse: message.text.length === 0,
  };
}

/** Executes the fixed scenarios sequentially. This seam accepts a model only for offline tests. */
export async function executeFixedChatScenarios(
  model: LiveChatModel,
  options: { signalFactory?: () => AbortSignal; now?: () => number } = {},
): Promise<LiveChatExecutionResult> {
  const start = (options.now ?? Date.now)();
  const now = options.now ?? Date.now;
  const signalFactory = options.signalFactory ?? (() => AbortSignal.timeout(CHAT_LIVE_DEADLINE_MS));
  const scenarios = createFixedChatScenarios();
  const successes: LiveInvocationSummary[] = [];
  const counters = { attempted: 0, fulfilled: 0, rejected: 0 };
  for (const [index, scenario] of scenarios.entries()) {
    const invocationStart = now();
    counters.attempted += 1;
    try {
      const response = await model.invoke([...scenario.messages], { signal: signalFactory() });
      counters.fulfilled += 1;
      successes.push(inspectLiveResponse(scenario.id, response, now() - invocationStart));
    } catch (error) {
      counters.rejected += 1;
      const classified = classifyLiveChatError(error);
      throw new LiveChatExperimentError({
        scenarioId: scenario.id,
        category: classified.category,
        httpStatus: classified.httpStatus,
        elapsedMs: Math.max(0, now() - start),
        counters: { ...counters },
        completedScenarios: successes.map((result) => result.scenarioId),
        notAttemptedScenarios: scenarios.slice(index + 1).map((item) => item.id),
      });
    }
  }
  return {
    successes,
    counters,
    completedScenarios: successes.map((result) => result.scenarioId),
    notAttemptedScenarios: [],
    elapsedMs: Math.max(0, now() - start),
  };
}

export function validateLiveArguments(args: readonly string[]): void {
  if (args.length !== 0) throw new ChatModelConfigurationError("Unexpected command-line arguments.");
}

function safeJson(value: unknown): string {
  return JSON.stringify(value, (key, item: unknown) => {
    if (typeof item === "string") return item.slice(0, 3000);
    if (item === null && ["httpStatus", "inputTokens", "outputTokens", "totalTokens", "thinkingTokens", "modelVersion", "finishReason", "truncated"].includes(key)) return "unavailable";
    return item;
  });
}

export async function runLiveChatExperiment(
  args: readonly string[],
  dependencies: { createModel?: typeof createChatModel; write?: (line: string) => void } = {},
): Promise<LiveChatExecutionResult> {
  validateLiveArguments(args);
  const createModel = dependencies.createModel ?? createChatModel;
  const model = createModel({ maxOutputTokens: 512 });
  const result = await executeFixedChatScenarios(model);
  (dependencies.write ?? console.log)(safeJson(result));
  return result;
}

async function main(): Promise<void> {
  const startedAt = Date.now();
  try {
    await runLiveChatExperiment(process.argv.slice(2));
  } catch (error) {
    if (error instanceof LiveChatExperimentError) {
      console.error(safeJson({ failedScenario: error.diagnostic.scenarioId, category: error.diagnostic.category, httpStatus: error.diagnostic.httpStatus, elapsedMs: error.diagnostic.elapsedMs, counters: error.diagnostic.counters, completedScenarios: error.diagnostic.completedScenarios, notAttemptedScenarios: error.diagnostic.notAttemptedScenarios }));
    } else if (error instanceof ChatModelConfigurationError) {
      console.error(safeJson({ failedScenario: null, category: "configuration", httpStatus: null, elapsedMs: Math.max(0, Date.now() - startedAt), counters: { attempted: 0, fulfilled: 0, rejected: 0 }, completedScenarios: [], notAttemptedScenarios: createFixedChatScenarios().map((scenario) => scenario.id) }));
    } else {
      const classified = classifyLiveChatError(error);
      console.error(safeJson({ failedScenario: null, category: classified.category, httpStatus: classified.httpStatus }));
    }
    process.exitCode = 1;
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) void main();
