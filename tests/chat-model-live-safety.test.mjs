import assert from "node:assert/strict";
import test from "node:test";
import { AIMessage, AIMessageChunk, HumanMessage, SystemMessage } from "@langchain/core/messages";
import {
  CHAT_LIVE_DEADLINE_MS,
  createFixedChatScenarios,
  LiveChatExperimentError,
  classifyLiveChatError,
  executeFixedChatScenarios,
  inspectLiveResponse,
  runLiveChatExperiment,
  validateLiveArguments,
} from "../dist/experiments/chat-model-live.js";
import { CHAT_MODEL, ChatModelConfigurationError } from "../dist/chat-model.js";

class FakeModel {
  calls = [];
  constructor(failureAt = -1) { this.failureAt = failureAt; }
  async invoke(messages, options) {
    const index = this.calls.length;
    this.calls.push({ messages: messages.map((message) => ({ type: message.type, content: structuredClone(message.content) })), signal: options?.signal });
    if (index === this.failureAt) throw Object.assign(new Error("synthetic-secret-do-not-print"), { status: 429 });
    return new AIMessage({
      content: [{ type: "text", text: `synthetic response ${index + 1}` }],
      usage_metadata: { input_tokens: 8, output_tokens: 5, total_tokens: 13, output_token_details: { reasoning: 2 } },
      response_metadata: { model_version: CHAT_MODEL, finish_reason: index === 2 ? "MAX_TOKENS" : "STOP", private: "must-not-leak" },
    });
  }
}

test("fixed scenario sequences have exact approved count, text, types, and order", () => {
  const scenarios = createFixedChatScenarios();
  assert.equal(scenarios.length, 3);
  assert.deepEqual(scenarios.map(({ id, messages }) => ({ id, messages: messages.map((message) => [message.type, message.text]) })), [
    { id: "basic-generation", messages: [["system", "You are a concise technical assistant."], ["human", "In one sentence, what does CSS Grid help a developer arrange?"]] },
    { id: "follow-up-without-history", messages: [["human", "What programming language did I say was my favorite?"]] },
    { id: "follow-up-with-explicit-history", messages: [["human", "My favorite programming language is TypeScript."], ["ai", "TypeScript is a useful choice."], ["human", "What programming language did I say was my favorite?"]] },
  ]);
  assert.ok(scenarios[0].messages[0] instanceof SystemMessage);
  assert.ok(scenarios[1].messages[0] instanceof HumanMessage);
  assert.ok(scenarios[2].messages[1] instanceof AIMessage);
});

test("unexpected arguments reject before model construction and no arbitrary prompt is accepted", async () => {
  assert.throws(() => validateLiveArguments(["prompt"]), /Unexpected command-line arguments/);
  let constructed = 0;
  await assert.rejects(runLiveChatExperiment(["--question", "secret"], { createModel: () => { constructed += 1; throw Error("should not construct"); } }));
  assert.equal(constructed, 0);
});

test("missing or blank credentials fail safely before any generation invocation", async () => {
  const old = process.env.GOOGLE_API_KEY;
  const oldGemini = process.env.GEMINI_API_KEY;
  try {
    delete process.env.GOOGLE_API_KEY;
    process.env.GEMINI_API_KEY = "synthetic-other-key";
    await assert.rejects(runLiveChatExperiment([], { write: () => {} }), (error) => error instanceof ChatModelConfigurationError && error.message === "GOOGLE_API_KEY is not configured.");
    process.env.GOOGLE_API_KEY = " \t ";
    await assert.rejects(runLiveChatExperiment([], { write: () => {} }), ChatModelConfigurationError);
  } finally {
    if (old === undefined) delete process.env.GOOGLE_API_KEY; else process.env.GOOGLE_API_KEY = old;
    if (oldGemini === undefined) delete process.env.GEMINI_API_KEY; else process.env.GEMINI_API_KEY = oldGemini;
  }
});

test("one model instance runs scenarios sequentially with no implicit history accumulation", async () => {
  const model = new FakeModel();
  const signals = [];
  let clock = 100;
  const result = await executeFixedChatScenarios(model, { signalFactory: () => { const signal = new AbortController().signal; signals.push(signal); return signal; }, now: () => clock++ });
  assert.equal(model.calls.length, 3);
  assert.deepEqual(model.calls.map((call) => call.messages.length), [2, 1, 3]);
  assert.deepEqual(model.calls[1].messages, [{ type: "human", content: "What programming language did I say was my favorite?" }]);
  assert.deepEqual(model.calls[2].messages.map((message) => message.type), ["human", "ai", "human"]);
  assert.equal(new Set(signals).size, 3);
  assert.deepEqual(result.counters, { attempted: 3, fulfilled: 3, rejected: 0 });
  assert.equal(result.completedScenarios.length, 3);
  assert.deepEqual(result.notAttemptedScenarios, []);
  assert.equal(result.successes[0].text, "synthetic response 1");
  assert.equal(result.successes[0].runtimeClass, "AIMessage");
  assert.equal(result.successes[0].isAIMessage, true);
  assert.equal(result.successes[0].isAIMessageChunk, false);
  assert.equal(result.successes[0].contentKind, "structured-array");
  assert.deepEqual(result.successes[0].contentBlockTypes, ["text"]);
  assert.equal(result.successes[0].thinkingTokens, 2);
  assert.equal(result.successes[2].truncated, true);
  assert.equal(result.successes[0].modelVersion, CHAT_MODEL);
});

test("live orchestration constructs exactly one model and gives each sequential request its own 30-second signal", async () => {
  const model = new FakeModel();
  const originalTimeout = AbortSignal.timeout;
  const timeouts = [];
  AbortSignal.timeout = (milliseconds) => {
    timeouts.push(milliseconds);
    return new AbortController().signal;
  };
  let factoryCalls = 0;
  const lines = [];
  try {
    const result = await runLiveChatExperiment([], {
      createModel: () => { factoryCalls += 1; return model; },
      write: (line) => lines.push(line),
    });
    assert.equal(result.counters.fulfilled, 3);
    assert.equal(factoryCalls, 1);
    assert.deepEqual(timeouts, [CHAT_LIVE_DEADLINE_MS, CHAT_LIVE_DEADLINE_MS, CHAT_LIVE_DEADLINE_MS]);
    assert.equal(model.calls.length, 3);
    assert.equal(lines.length, 1);
    assert.doesNotMatch(lines[0], /private|synthetic-secret/);
  } finally {
    AbortSignal.timeout = originalTimeout;
  }
});

test("first, second, and third scenario failures stop immediately with sanitized accounting", async (t) => {
  for (const failureAt of [0, 1, 2]) await t.test(`failure at ${failureAt + 1}`, async () => {
    const model = new FakeModel(failureAt);
    await assert.rejects(executeFixedChatScenarios(model), (error) => {
      assert.ok(error instanceof LiveChatExperimentError);
      assert.equal(error.diagnostic.scenarioId, createFixedChatScenarios()[failureAt].id);
      assert.equal(error.diagnostic.category, "rate-limit-or-quota");
      assert.equal(error.diagnostic.httpStatus, 429);
      assert.deepEqual(error.diagnostic.counters, { attempted: failureAt + 1, fulfilled: failureAt, rejected: 1 });
      assert.deepEqual(error.diagnostic.completedScenarios, createFixedChatScenarios().slice(0, failureAt).map((item) => item.id));
      assert.deepEqual(error.diagnostic.notAttemptedScenarios, createFixedChatScenarios().slice(failureAt + 1).map((item) => item.id));
      assert.doesNotMatch(JSON.stringify(error.diagnostic), /synthetic-secret|private/);
      return true;
    });
    assert.equal(model.calls.length, failureAt + 1);
  });
});

test("response inspection handles plain text, structured content, missing metadata, and bounded allowlists", async () => {
  const plain = inspectLiveResponse("s1", new AIMessage("plain"), 3);
  assert.equal(plain.contentKind, "string");
  assert.equal(plain.inputTokens, null);
  assert.equal(plain.outputTokens, null);
  assert.equal(plain.totalTokens, null);
  assert.equal(plain.thinkingTokens, null);
  assert.equal(plain.modelVersion, null);
  assert.equal(plain.finishReason, null);
  assert.equal(plain.truncated, null);
  const chunk = new AIMessageChunk([{ type: "text", text: "chunk text" }]);
  const summary = inspectLiveResponse("s2", chunk, 4);
  assert.equal(summary.isAIMessage, true);
  assert.equal(summary.isAIMessageChunk, true);
  assert.equal(summary.contentKind, "structured-array");
  assert.deepEqual(summary.contentBlockTypes, ["text"]);
  const hostile = new AIMessage({ content: [{ type: "text", text: "safe text" }], response_metadata: { model_name: "attacker-model", finish_reason: "secret" } });
  const safe = inspectLiveResponse("s3", hostile, 5);
  assert.equal(safe.modelVersion, null);
  assert.equal(safe.finishReason, null);
  assert.equal(safe.text, "safe text");
  const empty = inspectLiveResponse("empty", new AIMessage(""), 1);
  assert.equal(empty.text, "");
  assert.equal(empty.truncated, null);
  assert.equal(empty.emptyResponse, true);

  let output;
  await runLiveChatExperiment([], { createModel: () => ({ invoke: async () => new AIMessage("plain response") }), write: (line) => { output = line; } });
  const printed = JSON.parse(output);
  assert.equal(printed.successes[0].inputTokens, "unavailable");
  assert.equal(printed.successes[0].modelVersion, "unavailable");
  assert.equal(printed.successes[0].truncated, "unavailable");
});

test("error classification uses structured status and safe network/abort properties only", () => {
  assert.deepEqual(classifyLiveChatError(Object.assign(new Error("secret"), { status: 401 })), { category: "authentication", httpStatus: 401 });
  assert.deepEqual(classifyLiveChatError(Object.assign(new Error("secret"), { statusCode: 403 })), { category: "permission", httpStatus: 403 });
  assert.deepEqual(classifyLiveChatError(Object.assign(new Error("secret"), { response: { status: 429 } })), { category: "rate-limit-or-quota", httpStatus: 429 });
  assert.deepEqual(classifyLiveChatError(Object.assign(new Error("secret"), { status: 400 })), { category: "invalid-request", httpStatus: 400 });
  assert.deepEqual(classifyLiveChatError(Object.assign(new Error("secret"), { status: 503 })), { category: "provider-unavailable", httpStatus: 503 });
  assert.deepEqual(classifyLiveChatError(Object.assign(new Error("secret"), { code: "ECONNRESET" })), { category: "network", httpStatus: null });
  assert.deepEqual(classifyLiveChatError(Object.assign(new Error("secret"), { name: "AbortError", status: 9999 })), { category: "timeout-or-cancellation", httpStatus: null });
  assert.deepEqual(classifyLiveChatError(Object.assign(new Error("secret"), { status: "429" })), { category: "unknown", httpStatus: null });
  assert.deepEqual(classifyLiveChatError(new Error("429 secret")), { category: "unknown", httpStatus: null });
});

test("each request uses a 30-second client deadline and the command config is fixed", async () => {
  assert.equal(CHAT_LIVE_DEADLINE_MS, 30_000);
  const source = await (await import("node:fs/promises")).readFile(new URL("../package.json", import.meta.url), "utf8");
  const scripts = JSON.parse(source).scripts;
  assert.match(scripts["experiment:chat-model:live"], /--env-file-if-exists=\.env/);
  assert.match(scripts["experiment:chat-model:live"], /chat-model-live\.js/);
});

test("module import does not invoke or construct a live model", () => {
  assert.equal(typeof executeFixedChatScenarios, "function");
  assert.equal(process.exitCode, undefined);
});
