import { ChatModelConfigurationError } from "./chat-model.js";

export type AskDataset = "synthetic" | "tailwind";

export interface AskConfig {
  readonly dataset: AskDataset;
  readonly datasetLabel: string;
  readonly topK: number;
  readonly maxContextChars: number;
  readonly maxOutputTokens: number;
  readonly debug: boolean;
}

const SYNTHETIC_DATASET_LABEL = "Synthetic fixture dataset (4 approved files, 12 chunks)";
const TAILWIND_DATASET_LABEL = "Tailwind CSS v4.3 documentation snapshot (56 local MDX files, commit 7f92c221)";

function integer(value: string | undefined, fallback: number, name: string, minimum: number, maximum: number): number {
  if (value === undefined) return fallback;
  if (!/^\d+$/.test(value)) throw new ChatModelConfigurationError(`${name} must be an integer.`);
  const parsed = Number(value);
  if (!Number.isSafeInteger(parsed) || parsed < minimum || parsed > maximum) {
    throw new ChatModelConfigurationError(`${name} must be between ${minimum} and ${maximum}.`);
  }
  return parsed;
}

export function resolveAskConfig(env: NodeJS.ProcessEnv = process.env): AskConfig {
  const dataset = env.ASK_DATASET ?? "synthetic";
  if (dataset !== "synthetic" && dataset !== "tailwind") {
    throw new ChatModelConfigurationError('ASK_DATASET must be "synthetic" or "tailwind".');
  }
  const isTailwind = dataset === "tailwind";
  const debugValue = env.ASK_DEBUG ?? "false";
  if (debugValue !== "true" && debugValue !== "false") {
    throw new ChatModelConfigurationError('ASK_DEBUG must be "true" or "false".');
  }
  return {
    dataset,
    datasetLabel: isTailwind ? TAILWIND_DATASET_LABEL : SYNTHETIC_DATASET_LABEL,
    topK: integer(env.ASK_TOP_K, isTailwind ? 8 : 4, "ASK_TOP_K", 1, 100),
    maxContextChars: integer(env.ASK_MAX_CONTEXT_CHARS, isTailwind ? 16_000 : 5_000, "ASK_MAX_CONTEXT_CHARS", 0, 100_000),
    maxOutputTokens: integer(env.ASK_MAX_OUTPUT_TOKENS, 4_096, "ASK_MAX_OUTPUT_TOKENS", 1, 65_536),
    debug: debugValue === "true",
  };
}

/** Stops before any provider is constructed unless the active dataset is the approved synthetic fixture set. */
export function assertDatasetTransmissionAllowed(config: AskConfig): void {
  if (config.dataset === "tailwind") {
    throw new ChatModelConfigurationError(
      "Tailwind provider transmission is disabled: the pinned documentation is not open-source licensed and external processing permission has not been established and approved.",
    );
  }
}
