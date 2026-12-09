import { ChatGoogleGenerativeAI } from "@langchain/google-genai";

export const CHAT_MODEL = "gemini-3.5-flash-lite";
export const DEFAULT_MAX_OUTPUT_TOKENS = 512;
export const MAX_OUTPUT_TOKENS = 65_536;

export type ChatModelConfig = {
  maxOutputTokens?: number;
};

export class ChatModelConfigurationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ChatModelConfigurationError";
  }
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const prototype = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}

function resolveMaxOutputTokens(config: ChatModelConfig | undefined): number {
  if (config === undefined) return DEFAULT_MAX_OUTPUT_TOKENS;
  if (!isPlainObject(config)) {
    throw new ChatModelConfigurationError("Chat model configuration must be a plain object.");
  }

  if (Reflect.ownKeys(config).some((key) => key !== "maxOutputTokens")) {
    throw new ChatModelConfigurationError("Chat model configuration contains an unsupported property.");
  }

  const value = config.maxOutputTokens;
  if (value === undefined) return DEFAULT_MAX_OUTPUT_TOKENS;
  if (typeof value !== "number" || !Number.isSafeInteger(value) || value < 1 || value > MAX_OUTPUT_TOKENS) {
    throw new ChatModelConfigurationError("maxOutputTokens must be a safe integer from 1 through 65536.");
  }
  return value;
}

/** Creates the native Google chat model without making a generation request. */
export function createChatModel(config?: ChatModelConfig): ChatGoogleGenerativeAI {
  const maxOutputTokens = resolveMaxOutputTokens(config);
  const apiKey = process.env.GOOGLE_API_KEY;
  if (apiKey === undefined || apiKey.trim().length === 0) {
    throw new ChatModelConfigurationError("GOOGLE_API_KEY is not configured.");
  }

  return new ChatGoogleGenerativeAI({
    model: CHAT_MODEL,
    apiKey,
    maxOutputTokens,
    maxRetries: 0,
    streaming: false,
  });
}
