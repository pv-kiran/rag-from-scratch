import assert from "node:assert/strict";
import test from "node:test";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { AIMessage, HumanMessage, SystemMessage } from "@langchain/core/messages";
import { RunnableLambda } from "@langchain/core/runnables";
import {
  CHAT_MODEL,
  DEFAULT_MAX_OUTPUT_TOKENS,
  MAX_OUTPUT_TOKENS,
  ChatModelConfigurationError,
  createChatModel,
} from "../dist/chat-model.js";
import { DeterministicChatModel } from "../dist/experiments/chat-model-experiment.js";

const SYNTHETIC_KEY = "offline-test-key-not-valid";
const SYNTHETIC_OTHER_KEY = "offline-other-key-not-valid";

async function withEnvironment(values, operation) {
  const previous = new Map(Object.keys(values).map((key) => [key, process.env[key]]));
  for (const [key, value] of Object.entries(values)) {
    if (value === undefined) delete process.env[key];
    else process.env[key] = value;
  }
  try {
    return await operation();
  } finally {
    for (const [key, value] of previous) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
}

test("factory constructs the native model with its fixed model, defaults and Runnable methods without fetching", async () => {
  await withEnvironment({ GOOGLE_API_KEY: SYNTHETIC_KEY }, async () => {
    const originalFetch = globalThis.fetch;
    let fetchCalls = 0;
    globalThis.fetch = async () => {
      fetchCalls += 1;
      throw new Error("unexpected network request in offline test");
    };
    try {
      const model = createChatModel();
      assert.ok(model instanceof ChatGoogleGenerativeAI);
      assert.equal(model.model, CHAT_MODEL);
      assert.equal(model.maxOutputTokens, DEFAULT_MAX_OUTPUT_TOKENS);
      assert.equal(model.apiKey, SYNTHETIC_KEY);
      assert.equal(model.caller.maxRetries, 0);
      assert.equal(model.streaming, false);
      assert.equal(typeof model.invoke, "function");
      assert.equal(typeof model.pipe, "function");
      assert.equal(fetchCalls, 0);
    } finally {
      globalThis.fetch = originalFetch;
    }
  });
});

test("factory accepts explicit output limits and does not mutate configuration", async () => {
  await withEnvironment({ GOOGLE_API_KEY: SYNTHETIC_KEY }, async () => {
    for (const value of [1, 256, MAX_OUTPUT_TOKENS]) {
      const config = { maxOutputTokens: value };
      const before = structuredClone(config);
      assert.equal(createChatModel(config).maxOutputTokens, value);
      assert.deepEqual(config, before);
    }
    assert.equal(createChatModel({}).maxOutputTokens, DEFAULT_MAX_OUTPUT_TOKENS);
    assert.equal(createChatModel(undefined).maxOutputTokens, DEFAULT_MAX_OUTPUT_TOKENS);
    assert.equal(createChatModel({ maxOutputTokens: undefined }).maxOutputTokens, DEFAULT_MAX_OUTPUT_TOKENS);
  });
});

test("factory rejects invalid output limits with a fixed safe message", async () => {
  await withEnvironment({ GOOGLE_API_KEY: SYNTHETIC_KEY }, async () => {
    for (const value of [0, -1, 1.5, NaN, Infinity, -Infinity, Number.MAX_SAFE_INTEGER + 1, MAX_OUTPUT_TOKENS + 1, "512", null, true]) {
      assert.throws(
        () => createChatModel({ maxOutputTokens: value }),
        (error) => error instanceof ChatModelConfigurationError
          && error.message === "maxOutputTokens must be a safe integer from 1 through 65536.",
      );
    }
  });
});

test("factory rejects invalid object shapes and unknown keys without leaking values", async () => {
  await withEnvironment({ GOOGLE_API_KEY: SYNTHETIC_KEY }, async () => {
    const secretish = "SYNTHETIC-UNTRUSTED-VALUE";
    const symbolPropertyConfig = { maxOutputTokens: 5, [Symbol("unknown")]: true };
    for (const config of [null, [], new Date(), Object.create({ maxOutputTokens: 5 }), { maxOutputTokens: 5, [secretish]: true }, symbolPropertyConfig]) {
      assert.throws(() => createChatModel(config), (error) => {
        assert.ok(error instanceof ChatModelConfigurationError);
        assert.doesNotMatch(error.message, new RegExp(secretish));
        return true;
      });
    }
  });
});

test("factory reports missing and whitespace-only GOOGLE_API_KEY without fallback or value disclosure", async () => {
  await withEnvironment({ GOOGLE_API_KEY: undefined, GEMINI_API_KEY: SYNTHETIC_OTHER_KEY }, async () => {
    assert.throws(() => createChatModel(), (error) => {
      assert.ok(error instanceof ChatModelConfigurationError);
      assert.equal(error.message, "GOOGLE_API_KEY is not configured.");
      assert.doesNotMatch(error.message, /offline-test-key|offline-other-key/);
      return true;
    });
  });
  await withEnvironment({ GOOGLE_API_KEY: " \t\n ", GEMINI_API_KEY: SYNTHETIC_OTHER_KEY }, async () => {
    assert.throws(() => createChatModel(), (error) => error instanceof ChatModelConfigurationError);
  });
});

test("deterministic fake normalizes strings, preserves message arrays, and returns AIMessage", async () => {
  const model = new DeterministicChatModel({ responseText: "fixed response" });
  const fromString = await model.invoke("plain input");
  assert.ok(AIMessage.isInstance(fromString));
  assert.equal(fromString.text, "fixed response");
  assert.deepEqual(model.capturedMessages[0], [{ type: "human", content: "plain input" }]);

  const fromMessages = await model.invoke([
    new SystemMessage("system instruction"),
    new HumanMessage("question"),
  ]);
  assert.ok(AIMessage.isInstance(fromMessages));
  assert.deepEqual(model.capturedMessages[1], [
    { type: "system", content: "system instruction" },
    { type: "human", content: "question" },
  ]);
  assert.deepEqual(model.calls, { attempted: 2, fulfilled: 2, rejected: 0 });
});

test("fake captures are snapshots and do not add implicit history on repeated calls", async () => {
  const model = new DeterministicChatModel({ responseText: "fixed" });
  const first = new HumanMessage("first question");
  await model.invoke([first]);
  first.content = "mutated later";
  await model.invoke([new HumanMessage("second question")]);
  assert.deepEqual(model.capturedMessages, [
    [{ type: "human", content: "first question" }],
    [{ type: "human", content: "second question" }],
  ]);
  assert.deepEqual(model.calls, { attempted: 2, fulfilled: 2, rejected: 0 });
});

test("fake model propagates configured failure with one attempt and no application retry", async () => {
  const expected = new Error("synthetic failure");
  const model = new DeterministicChatModel({ responseText: "unused", error: expected });
  await assert.rejects(model.invoke("fail"), (error) => error === expected);
  assert.deepEqual(model.calls, { attempted: 1, fulfilled: 0, rejected: 1 });
});

test("fake model composes with native Runnable pipe", async () => {
  const model = new DeterministicChatModel({ responseText: "composed text" });
  const pipeline = model.pipe(new RunnableLambda({ func: (message) => message.text }));
  assert.equal(await pipeline.invoke("input"), "composed text");
  assert.deepEqual(model.calls, { attempted: 1, fulfilled: 1, rejected: 0 });
});
