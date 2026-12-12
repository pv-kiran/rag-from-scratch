import assert from "node:assert/strict";
import test from "node:test";
import {
  Runnable,
  RunnableLambda,
  RunnableSequence,
} from "@langchain/core/runnables";
import { runRunnableExperiment } from "../dist/experiments/runnable-experiment.js";

function deferred() {
  let resolve;
  const promise = new Promise((done) => { resolve = done; });
  return { promise, resolve };
}

test("RunnableLambda construction is inert and invoke forwards input and preserves output", async () => {
  let calls = 0;
  const runnable = RunnableLambda.from((input) => { calls += 1; return input.trim(); });
  assert.equal(calls, 0);
  assert.ok(runnable instanceof Runnable);
  const promise = runnable.invoke("  react  ");
  assert.ok(promise instanceof Promise);
  assert.equal(await promise, "react");
  assert.equal(calls, 1);
});

test("synchronous and asynchronous functions support repeatable invocation", async () => {
  const seen = [];
  const sync = RunnableLambda.from((value) => { seen.push(value); return value.toUpperCase(); });
  const asyncRunnable = RunnableLambda.from(async (value) => `${value}!`);
  assert.deepEqual(await Promise.all([sync.invoke("react"), sync.invoke("typescript")]), ["REACT", "TYPESCRIPT"]);
  assert.equal(await asyncRunnable.invoke("langchain"), "langchain!");
  assert.deepEqual(seen, ["react", "typescript"]);
});

test("structured RunnableLambda input, output and execution config remain distinct", async () => {
  const captured = [];
  const runnable = RunnableLambda.from((input, config) => {
    captured.push({ input, tags: config.tags, metadata: config.metadata });
    return { length: input.text.length, tagged: Boolean(config.tags?.length) };
  });
  assert.deepEqual(await runnable.invoke({ text: "RAG" }, { tags: ["synthetic"], metadata: { lesson: "7D" } }), {
    length: 3,
    tagged: true,
  });
  assert.deepEqual(captured[0], {
    input: { text: "RAG" },
    tags: ["synthetic"],
    metadata: { lesson: "7D" },
  });
});

test("pipe creates a reusable RunnableSequence and preserves sequential execution", async () => {
  const order = [];
  const trim = RunnableLambda.from((value) => { order.push("trim"); return value.trim(); });
  const upper = RunnableLambda.from((value) => { order.push("upper"); return value.toUpperCase(); });
  const prefix = RunnableLambda.from((value) => { order.push("prefix"); return `Result: ${value}`; });
  const chain = trim.pipe(upper).pipe(prefix);
  assert.ok(chain instanceof RunnableSequence);
  assert.deepEqual(order, []);
  assert.equal(await chain.invoke("  learning langchain  "), "Result: LEARNING LANGCHAIN");
  assert.deepEqual(order, ["trim", "upper", "prefix"]);
  assert.equal(await chain.invoke(" react "), "Result: REACT");
  const further = chain.pipe((value) => `${value}!`);
  assert.equal(await further.invoke("typescript"), "Result: TYPESCRIPT!");
});

test("composed Runnable supports batch and stream with complete-output stages", async () => {
  const trim = RunnableLambda.from((value) => value.trim());
  const upper = RunnableLambda.from((value) => value.toUpperCase());
  const chain = trim.pipe(upper);
  assert.deepEqual(await chain.batch([" react ", " typescript "]), ["REACT", "TYPESCRIPT"]);
  const stream = await chain.stream(" langchain ");
  const chunks = [];
  for await (const chunk of stream) chunks.push(chunk);
  assert.deepEqual(chunks, ["LANGCHAIN"]);
});

test("batch preserves input result order and supports an empty input list", async () => {
  let calls = 0;
  const runnable = RunnableLambda.from(async (value) => { calls += 1; return value.toUpperCase(); });
  assert.deepEqual(await runnable.batch(["react", "typescript", "langchain"]), ["REACT", "TYPESCRIPT", "LANGCHAIN"]);
  assert.equal(calls, 3);
  assert.deepEqual(await runnable.batch([]), []);
  assert.equal(calls, 3);
});

test("batch accepts shared and per-input configuration and rejects a mismatched config array", async () => {
  const seen = [];
  const runnable = RunnableLambda.from((input, config) => {
    seen.push(config.tags?.[0]);
    return input;
  });
  assert.deepEqual(await runnable.batch(["a", "b"], { tags: ["shared"] }), ["a", "b"]);
  assert.deepEqual(await runnable.batch(["c", "d"], [{ tags: ["first"] }, { tags: ["second"] }]), ["c", "d"]);
  assert.deepEqual(seen, ["shared", "shared", "first", "second"]);
  await assert.rejects(runnable.batch(["a", "b"], [{}]), /same length as the inputs/);
});

test("controlled maxConcurrency=2 permits out-of-order completion while preserving result order", async () => {
  const gates = new Map(["react", "typescript", "langchain"].map((input) => [input, deferred()]));
  const started = new Map(["react", "typescript", "langchain"].map((input) => [input, deferred()]));
  const done = new Map(["react", "typescript", "langchain"].map((input) => [input, deferred()]));
  const completionOrder = [];
  let active = 0;
  let maximumActive = 0;
  const runnable = RunnableLambda.from(async (input) => {
    active += 1;
    maximumActive = Math.max(maximumActive, active);
    started.get(input).resolve();
    await gates.get(input).promise;
    active -= 1;
    completionOrder.push(input);
    done.get(input).resolve();
    return input.toUpperCase();
  });
  const batchPromise = runnable.batch(["react", "typescript", "langchain"], { maxConcurrency: 2 });
  await Promise.all([started.get("react").promise, started.get("typescript").promise]);
  gates.get("typescript").resolve();
  await done.get("typescript").promise;
  await started.get("langchain").promise;
  gates.get("langchain").resolve();
  await done.get("langchain").promise;
  gates.get("react").resolve();
  await done.get("react").promise;
  assert.deepEqual(await batchPromise, ["REACT", "TYPESCRIPT", "LANGCHAIN"]);
  assert.deepEqual(completionOrder, ["typescript", "langchain", "react"]);
  assert.equal(maximumActive, 2);
});

test("default batch concurrency is reported as an observation, not asserted as a guarantee", async () => {
  const result = await runRunnableExperiment();
  assert.deepEqual(result.batches.defaultObserved.results, ["REACT", "TYPESCRIPT", "LANGCHAIN"]);
  assert.equal(result.batches.defaultObserved.invocations, 3);
  assert.equal(result.batches.defaultObserved.maximumActive, 3);
  assert.notDeepEqual(result.batches.bounded.completions, result.batches.bounded.results.map((value) => value.toLowerCase()));
});

test("batch rejection preserves the original error and does not cancel queued work", async () => {
  const result = await runRunnableExperiment();
  assert.equal(result.batchFailure.rejected, true);
  assert.equal(result.batchFailure.originalErrorPreserved, true);
  assert.deepEqual(result.batchFailure.starts, ["slow", "FAIL", "queued"]);
  assert.deepEqual(result.batchFailure.settled, ["slow", "queued"]);
  assert.equal(result.batchFailure.queuedWorkStartedAfterFailure, true);
  assert.equal(result.batchFailure.defaultBatchFailureAttempts, 1);
  assert.equal(result.batchFailure.returnExceptionsFailureAttempts, 1);
  assert.equal(result.batchFailure.automaticRetries, 0);
});

test("returnExceptions keeps the error in input order and successful outputs", async () => {
  const result = await runRunnableExperiment();
  assert.deepEqual(result.batchFailure.exceptionResults, ["REACT", "Error: synthetic batch failure", "LANGCHAIN"]);
  assert.deepEqual(result.batchFailure.exceptionCalls, ["react", "FAIL", "langchain"]);
});

test("ordinary function streaming emits one complete output", async () => {
  const result = await runRunnableExperiment();
  assert.deepEqual(result.streaming.completeChunks, ["REACT"]);
  assert.equal(result.streaming.completeChunkCount, 1);
  assert.deepEqual(result.streaming.completeLifecycle, [
    "complete-constructed",
    "complete-stream-called",
    "complete-function",
    "complete-stream-awaited",
    "complete-stream-consumed",
  ]);
});

test("generator runtime yields chunks and invoke aggregates despite declared generic mismatch", async () => {
  const result = await runRunnableExperiment();
  assert.deepEqual(result.streaming.generatorChunks, ["Learn", " LangChain", " step by step"]);
  assert.equal(result.streaming.reconstructed, "Learn LangChain step by step");
  assert.equal(result.streaming.invokeResult, "Learn LangChain step by step");
  assert.match(result.streaming.generatorDeclaredOutput, /AsyncGenerator<string, void, unknown>/);
  assert.equal(result.streaming.generatorDeclaredTypeVerified, true);
  assert.match(result.streaming.generatorEvents.join(","), /stream-called,generator-start,stream-awaited/);
  assert.deepEqual(result.streaming.returnedRunnable, {
    constructedInvocations: 0,
    output: "delegated: fixed delegation",
    factoryCalls: 1,
    innerCalls: 1,
  });
});

test("normal downstream lambda buffers generator chunks and emits one complete result", async () => {
  const result = await runRunnableExperiment();
  assert.deepEqual(result.streaming.composedChunks, ["LEARN LANGCHAIN STEP BY STEP"]);
  assert.deepEqual(result.streaming.composedEvents, [
    "upstream-start",
    "upstream-second",
    "upstream-third",
    "upstream-complete",
    "downstream:Learn LangChain step by step",
  ]);
});

test("stream iteration propagates errors after already yielded chunks", async () => {
  const result = await runRunnableExperiment();
  assert.deepEqual(result.streaming.errorChunks, ["partial"]);
  assert.equal(result.streaming.streamErrorDuringIteration, true);
  assert.equal(result.streaming.errorStreamCreationSucceeded, true);
  assert.deepEqual(result.streaming.errorEvents, ["yield-first", "throw-next"]);
});

test("RunnableConfig is forwarded to children without entering the business input", async () => {
  const result = await runRunnableExperiment();
  assert.equal(result.config.businessInputStayedSeparate, true);
  assert.deepEqual(result.config.captures, [
    { stage: "A", input: "  config  ", tags: ["phase-7d"], metadata: { source: "synthetic" } },
    { stage: "B", input: "config", tags: ["phase-7d"], metadata: { source: "synthetic" } },
  ]);
});

test("compatible input-output generics compose and incompatible concrete input is rejected by TypeScript", async () => {
  const result = await runRunnableExperiment();
  assert.deepEqual(result.types.output, { length: 4, isEmpty: false });
  assert.equal(result.types.incompatibleCompositionRejectedByTypeScript, true);
});

test("single and composed errors preserve identity and skip downstream stages", async () => {
  const result = await runRunnableExperiment();
  assert.equal(result.errors.syncErrorIdentityPreserved, true);
  assert.equal(result.errors.asyncErrorIdentityPreserved, true);
  assert.equal(result.errors.composedErrorObserved, true);
  assert.deepEqual(result.errors.stageOrder, ["A", "B"]);
  assert.equal(result.errors.downstreamSkipped, true);
  assert.equal(result.errors.applicationRetries, 0);
});

test("offline Runnable experiment invokes no external providers", async () => {
  const result = await runRunnableExperiment();
  assert.equal(result.invocationAccounting.realGenerationInvocations, 0);
  assert.equal(result.invocationAccounting.embeddingInvocations, 0);
});
