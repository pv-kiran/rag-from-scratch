import assert from "node:assert/strict";
import test from "node:test";
import { AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage, ToolMessage } from "@langchain/core/messages";
import { createSyntheticMessages, runChatModelExperiment } from "../dist/experiments/chat-model-experiment.js";

test("synthetic message classes have expected types and tool-call association", () => {
  const messages = createSyntheticMessages();
  assert.ok(SystemMessage.isInstance(messages.system));
  assert.ok(HumanMessage.isInstance(messages.human));
  assert.ok(AIMessage.isInstance(messages.ai));
  assert.ok(AIMessage.isInstance(messages.toolCall));
  assert.ok(ToolMessage.isInstance(messages.toolResult));
  assert.equal(messages.toolCall.tool_calls[0].name, "lookup_css_property");
  assert.equal(messages.toolCall.tool_calls[0].id, messages.toolResult.tool_call_id);
});

test("structured content is inspectable without casting content to string", () => {
  const structured = createSyntheticMessages().structured;
  assert.equal(structured.contentType, "object");
  assert.ok(Array.isArray(structured.content));
  assert.equal(structured.contentBlocks.length, 2);
  assert.equal(structured.text, "CSS Grid arranges items in rows and columns.Rows and columns form a two-dimensional layout.");
});

test("synthetic usage and response metadata are consistent and optional", () => {
  const messages = createSyntheticMessages();
  assert.deepEqual(messages.syntheticMetadata.usage_metadata, {
    input_tokens: 12,
    output_tokens: 9,
    total_tokens: 21,
  });
  assert.deepEqual(messages.syntheticMetadata.response_metadata, {
    model_provider: "synthetic-fixture",
    finish_reason: "stop",
  });
  assert.equal(messages.usageMetadataAbsent, true);
});

test("AIMessage and AIMessageChunk share accessors but have distinct runtime inheritance", () => {
  const messages = createSyntheticMessages();
  assert.equal(messages.ai.text, "CSS Grid is a two-dimensional layout system.");
  assert.ok(messages.ai.contentBlocks.length > 0);
  assert.deepEqual(messages.chunkRelationship, {
    type: "ai",
    isAiMessage: true,
    isAiMessageChunk: true,
    isBaseMessage: true,
    aiMessageChunkExtendsAiMessage: false,
    aiMessageChunkExtendsBaseMessage: true,
    directParentIsBaseMessageChunk: true,
    concatenatedContent: "A synthetic chunked message.",
  });
  assert.ok(BaseMessage.isInstance(new AIMessageChunk("chunk")));
});

test("offline experiment verifies each supplied history sequence and exact invocation accounting", async () => {
  const result = await runChatModelExperiment();
  assert.deepEqual(result.cumulativeFakeCalls, { attempted: 7, fulfilled: 6, rejected: 1 });
  assert.equal(result.nativeConstruction.generationInvocations, 0);
  assert.deepEqual(result.stringInput.captured, [{ type: "human", content: "What is CSS Grid?" }]);
  assert.deepEqual(result.messageArray.captured, [
    { type: "system", content: "You are a concise technical assistant." },
    { type: "human", content: "What is CSS Grid?" },
  ]);
  assert.deepEqual(result.history.captured[0], [{ type: "human", content: "What is my favorite programming language?" }]);
  assert.deepEqual(result.history.captured[1], [
    { type: "human", content: "My favorite programming language is TypeScript." },
    { type: "ai", content: "TypeScript is a useful choice." },
    { type: "human", content: "What is my favorite programming language?" },
  ]);
  assert.deepEqual(result.history.captured[2], [{ type: "human", content: "What is my favorite programming language?" }]);
  assert.equal(result.error.sameErrorPropagated, true);
  assert.equal(result.pipe.result, "Synthetic output for local Runnable composition.");
  assert.equal(result.realGenerationInvocations, 0);
  assert.equal(result.embeddingInvocations, 0);
  assert.equal(result.externalProviderHttpRequests, 0);
});
