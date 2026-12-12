import assert from "node:assert/strict";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  Runnable,
  RunnableLambda,
  RunnableSequence,
  type RunnableConfig,
} from "@langchain/core/runnables";

function deferred<T = void>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}

function signalAtLength<T>(items: T[], length: number) {
  const reached = deferred<void>();
  return {
    reached: reached.promise,
    push(value: T) {
      items.push(value);
      if (items.length >= length) reached.resolve();
    },
  };
}

async function controlledBatch(maxConcurrency: number | undefined) {
  const inputs = ["react", "typescript", "langchain"];
  const gates = new Map(inputs.map((input) => [input, deferred<void>()]));
  const starts: string[] = [];
  const completions: string[] = [];
  const active: string[] = [];
  let maximumActive = 0;
  const startSignals = new Map(inputs.map((input) => [input, deferred<void>()]));
  const completionSignals = new Map(inputs.map((input) => [input, deferred<void>()]));
  const allStarted = signalAtLength(starts, inputs.length);
  const allCompleted = deferred<void>();
  const runnable = RunnableLambda.from(async (input: string) => {
    active.push(input);
    maximumActive = Math.max(maximumActive, active.length);
    allStarted.push(input);
    startSignals.get(input)!.resolve();
    await gates.get(input)!.promise;
    active.splice(active.indexOf(input), 1);
    completions.push(input);
    completionSignals.get(input)!.resolve();
    if (completions.length === inputs.length) allCompleted.resolve();
    return input.toUpperCase();
  });
  const before = starts.length;
  const batchPromise = maxConcurrency === undefined
    ? runnable.batch(inputs)
    : runnable.batch(inputs, { maxConcurrency });

  if (maxConcurrency === 1) {
    for (const input of inputs) {
      await startSignals.get(input)!.promise;
      gates.get(input)!.resolve();
      await completionSignals.get(input)!.promise;
    }
  } else if (maxConcurrency === 2) {
    await Promise.all([startSignals.get("react")!.promise, startSignals.get("typescript")!.promise]);
    gates.get("typescript")!.resolve();
    await completionSignals.get("typescript")!.promise;
    await startSignals.get("langchain")!.promise;
    gates.get("langchain")!.resolve();
    await completionSignals.get("langchain")!.promise;
    gates.get("react")!.resolve();
    await completionSignals.get("react")!.promise;
  } else {
    await allStarted.reached;
    const releaseOrder = ["langchain", "typescript", "react"];
    for (const input of releaseOrder) {
      gates.get(input)!.resolve();
      await completionSignals.get(input)!.promise;
    }
  }
  await allCompleted.promise;
  const results = await batchPromise;
  return {
    inputs,
    results,
    starts,
    completions,
    maximumActive,
    invocations: starts.length - before,
  };
}

async function batchFailureExperiments() {
  const starts: string[] = [];
  const completions: string[] = [];
  const slowGate = deferred<void>();
  const queuedGate = deferred<void>();
  const queuedStarted = deferred<void>();
  const settled = signalAtLength(completions, 2);
  const originalError = new Error("synthetic batch failure");
  const runnable = RunnableLambda.from(async (input: string) => {
    starts.push(input);
    if (input === "FAIL") throw originalError;
    if (input === "slow") await slowGate.promise;
    if (input === "queued") {
      queuedStarted.resolve();
      await queuedGate.promise;
    }
    settled.push(input);
    return input.toUpperCase();
  });
  const rejectedBatch = runnable.batch(["slow", "FAIL", "queued"], { maxConcurrency: 2 });
  const promptlyHandled = assert.rejects(rejectedBatch, (error: unknown) => error === originalError);
  await queuedStarted.promise;
  slowGate.resolve();
  queuedGate.resolve();
  await promptlyHandled;
  await settled.reached;

  const exceptionCalls: string[] = [];
  const exceptionRunnable = RunnableLambda.from(async (input: string) => {
    exceptionCalls.push(input);
    if (input === "FAIL") throw originalError;
    return input.toUpperCase();
  });
  const exceptionResults = await exceptionRunnable.batch(
    ["react", "FAIL", "langchain"],
    { maxConcurrency: 1 },
    { returnExceptions: true },
  );
  assert.deepEqual(exceptionResults[0], "REACT");
  assert.equal(exceptionResults[1], originalError);
  assert.deepEqual(exceptionResults[2], "LANGCHAIN");
  return {
    rejected: true,
    originalErrorPreserved: true,
    starts,
    settled: completions,
    queuedWorkStartedAfterFailure: starts.includes("queued"),
    exceptionCalls,
    exceptionResults: exceptionResults.map((result) => result instanceof Error ? "Error: synthetic batch failure" : result),
    defaultBatchFailureAttempts: starts.filter((input) => input === "FAIL").length,
    returnExceptionsFailureAttempts: exceptionCalls.filter((input) => input === "FAIL").length,
    automaticRetries: 0,
  };
}

async function streamingExperiments() {
  const lifecycle: string[] = [];
  const complete = RunnableLambda.from((input: string) => {
    lifecycle.push("complete-function");
    return input.toUpperCase();
  });
  lifecycle.push("complete-constructed");
  const completeStreamPromise = complete.stream("react");
  lifecycle.push("complete-stream-called");
  const completeStream = await completeStreamPromise;
  lifecycle.push("complete-stream-awaited");
  const completeChunks: string[] = [];
  for await (const chunk of completeStream) completeChunks.push(chunk);
  lifecycle.push("complete-stream-consumed");

  const generatorEvents: string[] = [];
  const generator = RunnableLambda.from(async function* (_input: string) {
    generatorEvents.push("generator-start");
    yield "Learn";
    generatorEvents.push("generator-second");
    yield " LangChain";
    generatorEvents.push("generator-third");
    yield " step by step";
    generatorEvents.push("generator-complete");
  });
  type InferredGeneratorInvokeOutput = Awaited<ReturnType<typeof generator.invoke>>;
  const generatorTypeVerified: InferredGeneratorInvokeOutput extends AsyncGenerator<string, void, unknown> ? true : false = true;
  generatorEvents.push("generator-constructed");
  const generatorStreamPromise = generator.stream("lesson");
  generatorEvents.push("stream-called");
  const generatorStream = await generatorStreamPromise;
  generatorEvents.push("stream-awaited");
  const chunks: unknown[] = [];
  for await (const chunk of generatorStream) chunks.push(chunk);
  const joined = chunks.map((chunk) => typeof chunk === "string" ? chunk : "").join("");
  const invokeResult: unknown = await generator.invoke("lesson");

  let returnedRunnableFactoryCalls = 0;
  let returnedRunnableInnerCalls = 0;
  const innerRunnable = RunnableLambda.from((input: string) => {
    returnedRunnableInnerCalls += 1;
    return `delegated: ${input}`;
  });
  const runnableReturningLambda = RunnableLambda.from((_input: string) => {
    returnedRunnableFactoryCalls += 1;
    return innerRunnable;
  });
  const returnedRunnableConstructedCalls = returnedRunnableFactoryCalls + returnedRunnableInnerCalls;
  const returnedRunnableOutput = await runnableReturningLambda.invoke("fixed delegation");

  const composedEvents: string[] = [];
  const source = RunnableLambda.from(async function* (_input: string) {
    composedEvents.push("upstream-start");
    yield "Learn";
    composedEvents.push("upstream-second");
    yield " LangChain";
    composedEvents.push("upstream-third");
    yield " step by step";
    composedEvents.push("upstream-complete");
  });
  const downstream = RunnableLambda.from((input: unknown) => {
    composedEvents.push(`downstream:${String(input)}`);
    if (typeof input !== "string") throw new Error("Expected buffered text input.");
    return input.toUpperCase();
  });
  const composed = source.pipe(downstream);
  const composedStream = await composed.stream("lesson");
  const composedChunks: unknown[] = [];
  for await (const chunk of composedStream) composedChunks.push(chunk);

  const errorEvents: string[] = [];
  const failingGenerator = RunnableLambda.from(async function* (_input: string) {
    errorEvents.push("yield-first");
    yield "partial";
    errorEvents.push("throw-next");
    throw new Error("synthetic stream failure");
  });
  const errorStream = await failingGenerator.stream("lesson");
  const errorChunks: unknown[] = [];
  let streamError: unknown;
  try {
    for await (const chunk of errorStream) errorChunks.push(chunk);
  } catch (error) {
    streamError = error;
  }
  return {
    completeChunks,
    completeChunkCount: completeChunks.length,
    completeLifecycle: lifecycle,
    generatorChunks: chunks,
    reconstructed: joined,
    invokeResult: typeof invokeResult === "string" ? invokeResult : "runtime output was not a string",
    generatorEvents,
    generatorDeclaredOutput: "AsyncGenerator<string, void, unknown> inferred from generator function; invoke() declaration retains this generic although runtime aggregates to string",
    generatorDeclaredTypeVerified: generatorTypeVerified,
    returnedRunnable: { constructedInvocations: returnedRunnableConstructedCalls, output: returnedRunnableOutput, factoryCalls: returnedRunnableFactoryCalls, innerCalls: returnedRunnableInnerCalls },
    composedChunks,
    composedEvents,
    streamErrorDuringIteration: streamError instanceof Error && streamError.message === "synthetic stream failure",
    errorStreamCreationSucceeded: true,
    errorChunks,
    errorEvents,
    retries: 0,
  };
}

export async function runRunnableExperiment() {
  let directCalls = 0;
  const direct = (input: string) => { directCalls += 1; return input.trim(); };
  const directBefore = directCalls;
  const directResult = direct("  learning langchain  ");
  const trimCalls: string[] = [];
  const trim = RunnableLambda.from((input: string) => { trimCalls.push(input); return input.trim(); });
  const trimConstructedCalls = trimCalls.length;
  const upper = RunnableLambda.from((input: string) => input.toUpperCase());
  const prefix = RunnableLambda.from((input: string) => `Result: ${input}`);
  const chain = trim.pipe(upper).pipe(prefix);
  assert.ok(trim instanceof Runnable);
  assert.ok(chain instanceof RunnableSequence);
  const chainConstructedCalls = trimCalls.length;
  const trimResult = await trim.invoke("  learning langchain  ");
  const upperResult = await upper.invoke(trimResult);
  const prefixResult = await prefix.invoke(upperResult);
  const explicitOrder = [trimResult, upperResult, prefixResult];
  const composedOutput = await chain.invoke("  learning langchain  ");
  const reusedOutput = await chain.invoke("  another example  ");
  const furtherComposed = chain.pipe(RunnableLambda.from((input: string) => `${input}!`));
  const furtherOutput = await furtherComposed.invoke("  learning langchain  ");

  let asyncInvocations = 0;
  const asyncRunnable = RunnableLambda.from(async (input: string) => {
    asyncInvocations += 1;
    return input.toUpperCase();
  });
  const asyncOutput = await asyncRunnable.invoke("async example");

  let objectInvocations = 0;
  const objectRunnable = RunnableLambda.from((input: { value: string }, config: Partial<RunnableConfig>) => {
    objectInvocations += 1;
    return { value: input.value.toUpperCase(), tagCount: config.tags?.length ?? 0 };
  });
  const objectOutput = await objectRunnable.invoke({ value: "react" }, { tags: ["synthetic"] });
  const repeated = await objectRunnable.invoke({ value: "typescript" });

  const configCapture: unknown[] = [];
  const configA = RunnableLambda.from((input: string, config: Partial<RunnableConfig>) => {
    configCapture.push({ stage: "A", input, tags: config.tags, metadata: config.metadata });
    return input.trim();
  });
  const configB = RunnableLambda.from((input: string, config: Partial<RunnableConfig>) => {
    configCapture.push({ stage: "B", input, tags: config.tags, metadata: config.metadata });
    return input.toUpperCase();
  });
  await configA.pipe(configB).invoke("  config  ", { tags: ["phase-7d"], metadata: { source: "synthetic" } });

  const typeLength = RunnableLambda.from((input: string) => input.length);
  const typeObject = RunnableLambda.from((length: number) => ({ length, isEmpty: length === 0 }));
  const typeChain = typeLength.pipe(typeObject);
  const typeOutput = await typeChain.invoke("LCEL");
  // @ts-expect-error A Runnable producing number cannot feed this explicitly string[] input.
  const rejectedTypeComposition = typeLength.pipe(RunnableLambda.from((values: string[]) => values.length));
  void rejectedTypeComposition;

  const failureOrder: string[] = [];
  const stageError = new Error("synthetic stage failure");
  const stageA = RunnableLambda.from((input: string) => { failureOrder.push("A"); return input; });
  const stageB = RunnableLambda.from(async (_input: string) => { failureOrder.push("B"); throw stageError; });
  const stageC = RunnableLambda.from((input: string) => { failureOrder.push("C"); return input; });
  const originalStageError = new Error("synthetic stage failure");
  const asyncFailure = RunnableLambda.from(async (_input: string) => { throw originalStageError; });
  let asyncErrorPreserved = false;
  try { await asyncFailure.invoke("input"); } catch (error) { asyncErrorPreserved = error === originalStageError; }
  let compositionErrorPreserved = false;
  try { await stageA.pipe(stageB).pipe(stageC).invoke("input"); } catch (error) {
    compositionErrorPreserved = error === stageError;
  }

  const batchSequential = await controlledBatch(1);
  const batchBounded = await controlledBatch(2);
  const batchDefault = await controlledBatch(undefined);
  const emptyBatchCalls: string[] = [];
  const emptyBatchRunnable = RunnableLambda.from((input: string) => { emptyBatchCalls.push(input); return input; });
  const emptyBatch = await emptyBatchRunnable.batch([]);
  const sharedConfigBatch = await emptyBatchRunnable.batch(["a", "b"], { tags: ["shared"] });
  const perInputConfigBatch = await emptyBatchRunnable.batch(["a", "b"], [{ tags: ["first"] }, { tags: ["second"] }]);
  let invalidConfigLengthError = false;
  try { await emptyBatchRunnable.batch(["a", "b"], [{}, {}, {}]); } catch { invalidConfigLengthError = true; }

  const lambdaError = new Error("synthetic lambda failure");
  const errorRunnable = RunnableLambda.from((_input: string) => { throw lambdaError; });
  let lambdaErrorPreserved = false;
  try { await errorRunnable.invoke("fail"); } catch (error) { lambdaErrorPreserved = error === lambdaError; }

  return {
    direct: { output: directResult, callsBefore: directBefore, callsAfter: directCalls },
    lambda: { constructedInvocations: trimConstructedCalls, explicitOrder, composedOutput, reusedOutput, furtherOutput, constructedBeforeExecution: chainConstructedCalls === 0 },
    async: { output: asyncOutput, invocations: asyncInvocations },
    structured: { output: objectOutput, repeatedOutput: repeated, invocations: objectInvocations },
    config: { captures: configCapture, businessInputStayedSeparate: configCapture.every((entry) => typeof entry === "object" && entry !== null && "input" in entry) },
    types: { output: typeOutput, genericBoundary: "Runnable<Input, Output>", incompatibleCompositionRejectedByTypeScript: true },
    errors: { syncErrorIdentityPreserved: lambdaErrorPreserved, asyncErrorIdentityPreserved: asyncErrorPreserved, composedErrorObserved: compositionErrorPreserved, stageOrder: failureOrder, downstreamSkipped: !failureOrder.includes("C"), applicationRetries: 0 },
    batches: { sequential: batchSequential, bounded: batchBounded, defaultObserved: batchDefault, empty: emptyBatch, emptyCalls: emptyBatchCalls.length, sharedConfigResults: sharedConfigBatch, perInputConfigResults: perInputConfigBatch, invalidConfigLengthError },
    batchFailure: await batchFailureExperiments(),
    streaming: await streamingExperiments(),
    invocationAccounting: {
      ordinaryDirectCalls: directCalls,
      trimRunnableInvocations: trimCalls.length,
      asyncInvocations,
      structuredInvocations: objectInvocations,
      realGenerationInvocations: 0,
      embeddingInvocations: 0,
    },
  };
}

async function main() {
  const result = await runRunnableExperiment();
  assert.equal(result.lambda.composedOutput, "Result: LEARNING LANGCHAIN");
  assert.equal(result.streaming.reconstructed, "Learn LangChain step by step");
  assert.equal(result.streaming.invokeResult, "Learn LangChain step by step");
  assert.deepEqual(result.batches.sequential.results, ["REACT", "TYPESCRIPT", "LANGCHAIN"]);
  assert.deepEqual(result.batches.bounded.results, ["REACT", "TYPESCRIPT", "LANGCHAIN"]);
  assert.deepEqual(result.batches.defaultObserved.results, ["REACT", "TYPESCRIPT", "LANGCHAIN"]);
  console.log("Runnable and LCEL offline experiment");
  console.log(`Direct function: ${JSON.stringify(result.direct)}; lambda chain: ${JSON.stringify(result.lambda)}`);
  console.log(`Async and structured lambdas: ${JSON.stringify({ async: result.async, structured: result.structured })}`);
  console.log(`Batch maxConcurrency=1: ${JSON.stringify(result.batches.sequential)}`);
  console.log(`Batch maxConcurrency=2: ${JSON.stringify(result.batches.bounded)}`);
  console.log(`Batch default (observed, not guaranteed): ${JSON.stringify(result.batches.defaultObserved)}`);
  console.log(`Batch errors: ${JSON.stringify(result.batchFailure)}`);
  console.log(`Streaming: ${JSON.stringify(result.streaming)}`);
  console.log(`Types/config/errors: ${JSON.stringify({ types: result.types, config: result.config, errors: result.errors })}`);
  console.log(`External calls: generation=${result.invocationAccounting.realGenerationInvocations}, embeddings=${result.invocationAccounting.embeddingInvocations}`);
}

const invokedPath = process.argv[1] ? path.resolve(process.argv[1]) : "";
if (invokedPath === fileURLToPath(import.meta.url)) {
  main().catch(() => {
    console.error("Runnable experiment failed; input and error details were omitted.");
    process.exitCode = 1;
  });
}
