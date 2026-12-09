import assert from "node:assert/strict";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { AIMessage, AIMessageChunk, BaseMessage, BaseMessageChunk, HumanMessage, SystemMessage, ToolMessage } from "@langchain/core/messages";
import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import type { CallbackManagerForLLMRun } from "@langchain/core/callbacks/manager";
import type { ChatResult } from "@langchain/core/outputs";
import { RunnableLambda } from "@langchain/core/runnables";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { CHAT_MODEL, createChatModel } from "../chat-model.js";

export const OFFLINE_SYNTHETIC_API_KEY = "offline-synthetic-key-not-valid";
export const CSS_QUESTION = "What is CSS Grid?";
export const HISTORY_QUESTION = "What is my favorite programming language?";
export const PRIOR_HUMAN_TEXT = "My favorite programming language is TypeScript.";
export const PRIOR_AI_TEXT = "TypeScript is a useful choice.";

export interface CapturedMessage {
  type: string;
  content: unknown;
}

export interface FakeChatCallCounts {
  attempted: number;
  fulfilled: number;
  rejected: number;
}

export interface DeterministicChatModelOptions {
  responseText: string;
  error?: Error;
}

/** Test/experiment-only model that exercises BaseChatModel input normalization. */
export class DeterministicChatModel extends BaseChatModel {
  readonly capturedMessages: CapturedMessage[][] = [];
  readonly calls: FakeChatCallCounts = { attempted: 0, fulfilled: 0, rejected: 0 };
  private readonly responseText: string;
  private readonly configuredError?: Error;

  constructor(options: DeterministicChatModelOptions) {
    super({ maxRetries: 0 });
    this.responseText = options.responseText;
    this.configuredError = options.error;
  }

  _llmType(): string {
    return "phase-7a-deterministic-chat-model";
  }

  async _generate(
    messages: BaseMessage[],
    _options: this["ParsedCallOptions"],
    _runManager?: CallbackManagerForLLMRun,
  ): Promise<ChatResult> {
    this.calls.attempted += 1;
    this.capturedMessages.push(messages.map((message) => ({
      type: message.type,
      content: structuredClone(message.content),
    })));

    if (this.configuredError !== undefined) {
      this.calls.rejected += 1;
      throw this.configuredError;
    }

    this.calls.fulfilled += 1;
    return {
      generations: [{
        text: this.responseText,
        message: new AIMessage(this.responseText),
      }],
    };
  }
}

export function createSyntheticMessages() {
  const system = new SystemMessage("You are a concise technical assistant.");
  const human = new HumanMessage(CSS_QUESTION);
  const ai = new AIMessage("CSS Grid is a two-dimensional layout system.");
  const toolCallId = "synthetic-css-tool-call-1";
  const toolCall = new AIMessage({
    content: "I will look up a CSS display property.",
    tool_calls: [{
      id: toolCallId,
      name: "lookup_css_property",
      args: { property: "display" },
      type: "tool_call",
    }],
  });
  const toolResult = new ToolMessage({
    content: "The display property controls how an element participates in layout.",
    tool_call_id: toolCallId,
  });
  const structured = new AIMessage({
    content: [
      { type: "text", text: "CSS Grid arranges items in rows and columns." },
      { type: "text", text: "Rows and columns form a two-dimensional layout." },
    ],
  });
  const syntheticMetadata = new AIMessage({
    id: "synthetic-ai-message-1",
    content: "This message has fabricated metadata for the offline fixture.",
    usage_metadata: { input_tokens: 12, output_tokens: 9, total_tokens: 21 },
    response_metadata: { model_provider: "synthetic-fixture", finish_reason: "stop" },
  });
  const withoutUsage = new AIMessage("Optional usage metadata is absent from this fixture.");
  const chunkA = new AIMessageChunk("A synthetic ");
  const chunkB = new AIMessageChunk("chunked message.");
  const joined = chunkA.concat(chunkB);

  assert.equal(toolCall.tool_calls?.[0]?.id, toolResult.tool_call_id);
  assert.ok(SystemMessage.isInstance(system));
  assert.ok(HumanMessage.isInstance(human));
  assert.ok(AIMessage.isInstance(ai));
  assert.ok(ToolMessage.isInstance(toolResult));
  assert.ok(AIMessage.isInstance(syntheticMetadata));
  assert.ok(AIMessageChunk.isInstance(chunkA));
  assert.equal(AIMessage.isInstance(chunkA), true);
  assert.equal(Object.getPrototypeOf(AIMessageChunk.prototype), BaseMessageChunk.prototype);
  assert.equal(Object.getPrototypeOf(BaseMessageChunk.prototype), BaseMessage.prototype);
  assert.equal(typeof structured.content, "object");
  assert.ok(Array.isArray(structured.content));

  return {
    system,
    human,
    ai,
    toolCall,
    toolResult,
    toolCallId,
    structured: {
      contentType: typeof structured.content,
      content: structured.content,
      text: structured.text,
      contentBlocks: structured.contentBlocks,
    },
    syntheticMetadata: {
      id: syntheticMetadata.id,
      usage_metadata: syntheticMetadata.usage_metadata,
      response_metadata: syntheticMetadata.response_metadata,
      content: syntheticMetadata.content,
    },
    usageMetadataAbsent: withoutUsage.usage_metadata === undefined,
    chunkRelationship: {
      type: chunkA.type,
      isAiMessage: AIMessage.isInstance(chunkA),
      isAiMessageChunk: AIMessageChunk.isInstance(chunkA),
      isBaseMessage: BaseMessage.isInstance(chunkA),
      aiMessageChunkExtendsAiMessage: AIMessage.prototype.isPrototypeOf(chunkA),
      aiMessageChunkExtendsBaseMessage: BaseMessage.prototype.isPrototypeOf(chunkA),
      directParentIsBaseMessageChunk: Object.getPrototypeOf(AIMessageChunk.prototype) === BaseMessageChunk.prototype,
      concatenatedContent: joined.text,
    },
  };
}

async function inspectNativeConstructionWithoutNetwork() {
  const previousKey = process.env.GOOGLE_API_KEY;
  const previousFetch = globalThis.fetch;
  process.env.GOOGLE_API_KEY = OFFLINE_SYNTHETIC_API_KEY;
  globalThis.fetch = async () => {
    throw new Error("Network access is disabled during native constructor verification.");
  };
  try {
    const model = createChatModel();
    assert.ok(model instanceof ChatGoogleGenerativeAI);
    assert.equal(model.model, CHAT_MODEL);
    assert.equal(model.maxOutputTokens, 512);
    assert.equal(model.streaming, false);
    return { nativeModelConstructed: true, modelId: model.model, maxOutputTokens: model.maxOutputTokens, generationInvocations: 0, networkFetchCalls: 0 };
  } finally {
    globalThis.fetch = previousFetch;
    if (previousKey === undefined) delete process.env.GOOGLE_API_KEY;
    else process.env.GOOGLE_API_KEY = previousKey;
  }
}

function messageSequence(model: DeterministicChatModel, index: number): CapturedMessage[] {
  const captured = model.capturedMessages[index];
  assert.ok(captured, `Expected captured message sequence ${index + 1}`);
  return captured;
}

export async function runChatModelExperiment() {
  const messages = createSyntheticMessages();
  const nativeConstruction = await inspectNativeConstructionWithoutNetwork();

  const stringModel = new DeterministicChatModel({ responseText: "Synthetic response for CSS Grid." });
  const stringResponse = await stringModel.invoke(CSS_QUESTION);
  assert.ok(AIMessage.isInstance(stringResponse));
  assert.deepEqual(messageSequence(stringModel, 0), [{ type: "human", content: CSS_QUESTION }]);

  const arrayModel = new DeterministicChatModel({ responseText: "Synthetic response for the supplied message array." });
  const arrayResponse = await arrayModel.invoke([messages.system, messages.human]);
  assert.ok(AIMessage.isInstance(arrayResponse));
  assert.deepEqual(messageSequence(arrayModel, 0), [
    { type: "system", content: "You are a concise technical assistant." },
    { type: "human", content: CSS_QUESTION },
  ]);

  const historyModel = new DeterministicChatModel({ responseText: "Synthetic response; input history is captured separately." });
  const followUp = new HumanMessage(HISTORY_QUESTION);
  await historyModel.invoke([followUp]);
  await historyModel.invoke([
    new HumanMessage(PRIOR_HUMAN_TEXT),
    new AIMessage(PRIOR_AI_TEXT),
    new HumanMessage(HISTORY_QUESTION),
  ]);
  await historyModel.invoke([new HumanMessage(HISTORY_QUESTION)]);
  assert.deepEqual(messageSequence(historyModel, 0), [{ type: "human", content: HISTORY_QUESTION }]);
  assert.deepEqual(messageSequence(historyModel, 1), [
    { type: "human", content: PRIOR_HUMAN_TEXT },
    { type: "ai", content: PRIOR_AI_TEXT },
    { type: "human", content: HISTORY_QUESTION },
  ]);
  assert.deepEqual(messageSequence(historyModel, 2), [{ type: "human", content: HISTORY_QUESTION }]);

  const expectedError = new Error("synthetic offline chat failure");
  const errorModel = new DeterministicChatModel({ responseText: "unused", error: expectedError });
  let caught: unknown;
  try {
    await errorModel.invoke(CSS_QUESTION);
  } catch (error) {
    caught = error;
  }
  assert.equal(caught, expectedError);

  const pipeModel = new DeterministicChatModel({ responseText: "Synthetic output for local Runnable composition." });
  const composed = pipeModel.pipe(new RunnableLambda({ func: (message: AIMessage) => message.text }));
  const composedResult = await composed.invoke(CSS_QUESTION);
  assert.equal(composedResult, "Synthetic output for local Runnable composition.");

  const attempted = stringModel.calls.attempted + arrayModel.calls.attempted + historyModel.calls.attempted + errorModel.calls.attempted + pipeModel.calls.attempted;
  const fulfilled = stringModel.calls.fulfilled + arrayModel.calls.fulfilled + historyModel.calls.fulfilled + errorModel.calls.fulfilled + pipeModel.calls.fulfilled;
  const rejected = stringModel.calls.rejected + arrayModel.calls.rejected + historyModel.calls.rejected + errorModel.calls.rejected + pipeModel.calls.rejected;
  assert.deepEqual({ attempted, fulfilled, rejected }, { attempted: 7, fulfilled: 6, rejected: 1 });

  return {
    messages,
    nativeConstruction,
    stringInput: { captured: stringModel.capturedMessages[0], responseType: stringResponse.type, responseText: stringResponse.text, calls: stringModel.calls },
    messageArray: { captured: arrayModel.capturedMessages[0], responseType: arrayResponse.type, responseText: arrayResponse.text, calls: arrayModel.calls },
    history: { captured: historyModel.capturedMessages, calls: historyModel.calls },
    error: { sameErrorPropagated: caught === expectedError, calls: errorModel.calls },
    pipe: { result: composedResult, calls: pipeModel.calls },
    cumulativeFakeCalls: { attempted, fulfilled, rejected },
    realGenerationInvocations: 0,
    embeddingInvocations: 0,
    externalProviderHttpRequests: 0,
  };
}

async function main(): Promise<void> {
  const result = await runChatModelExperiment();
  console.log("Offline LangChain chat model and message experiment (synthetic content only)");
  console.log(`Native model construction=${JSON.stringify(result.nativeConstruction)}; factory default=${CHAT_MODEL}/512 tokens; no invoke()`);
  console.log(`Message types: system=${result.messages.system.type}, human=${result.messages.human.type}, ai=${result.messages.ai.type}, tool=${result.messages.toolResult.type}; tool call matched=${result.messages.toolCall.tool_calls?.[0]?.id === result.messages.toolResult.tool_call_id}`);
  console.log(`Structured AIMessage content: typeof=${result.messages.structured.contentType}; blocks=${result.messages.structured.contentBlocks.length}; text=${JSON.stringify(result.messages.structured.text)}`);
  console.log(`Synthetic metadata usage=${JSON.stringify(result.messages.syntheticMetadata.usage_metadata)}; optional usage absent=${result.messages.usageMetadataAbsent}`);
  console.log(`AIMessageChunk: ${JSON.stringify(result.messages.chunkRelationship)}`);
  console.log(`String input captured=${JSON.stringify(result.stringInput.captured)}; response=${result.stringInput.responseType}/${JSON.stringify(result.stringInput.responseText)}; calls=${JSON.stringify(result.stringInput.calls)}`);
  console.log(`Message array captured=${JSON.stringify(result.messageArray.captured)}; response=${result.messageArray.responseType}; calls=${JSON.stringify(result.messageArray.calls)}`);
  console.log(`History captures=${JSON.stringify(result.history.captured)}; calls=${JSON.stringify(result.history.calls)}`);
  console.log(`Error propagated=${result.error.sameErrorPropagated}; calls=${JSON.stringify(result.error.calls)}; pipe=${JSON.stringify(result.pipe)}`);
  console.log(`Cumulative fake calls=${JSON.stringify(result.cumulativeFakeCalls)}; real generation=${result.realGenerationInvocations}; embeddings=${result.embeddingInvocations}; HTTP requests=${result.externalProviderHttpRequests}`);
  console.log("All model responses, message metadata and tool data above are local synthetic fixtures, not Gemini output.");
}

const invokedPath = process.argv[1] ? path.resolve(process.argv[1]) : "";
if (invokedPath === fileURLToPath(import.meta.url)) {
  main().catch(() => {
    console.error("Offline chat model experiment failed; raw errors and credentials were omitted.");
    process.exitCode = 1;
  });
}
