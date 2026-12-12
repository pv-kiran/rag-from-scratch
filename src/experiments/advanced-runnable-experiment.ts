import assert from "node:assert/strict";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  Runnable,
  RunnableAssign,
  RunnableLambda,
  RunnableMap,
  RunnableParallel,
  RunnablePassthrough,
  RunnableSequence,
  type RunnableConfig,
} from "@langchain/core/runnables";

const CONTROL_WAIT_TIMEOUT_MS = 2_000;

function deferred<T = void>() {
  let resolve!: (value: T | PromiseLike<T>) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}

async function boundedWait<T>(promise: Promise<T>, label: string): Promise<T> {
  let timer: NodeJS.Timeout | undefined;
  const timeout = new Promise<never>((_resolve, reject) => {
    timer = setTimeout(() => reject(new Error(`Timed out waiting for ${label}.`)), CONTROL_WAIT_TIMEOUT_MS);
  });
  try {
    return await Promise.race([promise, timeout]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}

async function settleOperation<T>(promise: Promise<T>, label: string): Promise<T> {
  return boundedWait(promise, `controlled operation settlement: ${label}`);
}

interface BranchProbeOptions {
  readonly omitStartSignal?: string;
  readonly lateStartSignal?: string;
  readonly failBranch?: string;
  readonly failAssertion?: boolean;
  readonly onCleanup?: (result: { settled: boolean; active: number; events: readonly string[] }) => void;
}

async function controlledBranches(maxConcurrency?: number, options: BranchProbeOptions = {}) {
  const names = ["first", "second"] as const;
  const gates = new Map(names.map((name) => [name, deferred<void>()]));
  const started = new Map(names.map((name) => [name, deferred<void>()]));
  const finished = new Map(names.map((name) => [name, deferred<void>()]));
  const lateStartGates = new Map(names.map((name) => [name, deferred<void>()]));
  const events: string[] = [];
  let active = 0;
  let maximumActive = 0;
  const steps = Object.fromEntries(names.map((name) => [name, RunnableLambda.from(async (value: string) => {
    if (options.lateStartSignal === name) await lateStartGates.get(name)!.promise;
    events.push(`${name}:start:${value}`);
    active += 1;
    maximumActive = Math.max(maximumActive, active);
    if (options.omitStartSignal !== name) started.get(name)!.resolve();
    try {
      await gates.get(name)!.promise;
      if (options.failBranch === name) throw new Error(`Synthetic ${name} branch failure.`);
      events.push(`${name}:complete:${value}`);
      return `${name}:${value}`;
    } finally {
      active -= 1;
      finished.get(name)!.resolve();
    }
  })]));
  const map = new RunnableMap({ steps });
  const promise = maxConcurrency === undefined
    ? map.invoke("same input")
    : map.invoke("same input", { maxConcurrency });
  const promptlyHandled = promise.then((value) => ({ value }), (error: unknown) => ({ error }));
  let primaryError: unknown;
  try {
    await boundedWait(Promise.all(names.map((name) => started.get(name)!.promise)), "all parallel branch start signals");
    if (options.failBranch !== undefined) {
      gates.get("second")!.resolve();
      gates.get("first")!.resolve();
      const outcome = await settleOperation(promptlyHandled, "parallel branch failure probe");
      if ("error" in outcome) throw outcome.error;
      throw new Error("Expected the injected branch to reject.");
    }
    gates.get("second")!.resolve();
    await boundedWait(finished.get("second")!.promise, "second branch completion signal");
    gates.get("first")!.resolve();
    await boundedWait(finished.get("first")!.promise, "first branch completion signal");
    const result = await settleOperation(promptlyHandled, "parallel invocation");
    if ("error" in result) throw result.error;
    if (options.failAssertion) assert.fail("Injected assertion failure after controlled branches completed.");
    return { result: result.value, events, maximumActive, starts: events.filter((event) => event.includes(":start:")), completions: events.filter((event) => event.includes(":complete:")), cleanupSettled: true };
  } catch (error) {
    primaryError = error;
    throw error;
  } finally {
    gates.forEach((gate) => gate.resolve());
    lateStartGates.forEach((gate) => gate.resolve());
    started.forEach((signal) => signal.resolve());
    try {
      await settleOperation(Promise.all([promptlyHandled, Promise.all([...finished.values()])]), "all parallel branches and invocation cleanup");
      options.onCleanup?.({ settled: true, active, events: [...events] });
    } catch (cleanupError) {
      options.onCleanup?.({ settled: false, active, events: [...events] });
      if (primaryError !== undefined) throw new Error("Controlled branch cleanup did not settle.", { cause: cleanupError });
      throw cleanupError;
    }
  }
}

export async function runConcurrencyFaultInjection() {
  const missingSignalCleanup: Array<{ settled: boolean; active: number; events: readonly string[] }> = [];
  let missingSignalError = "";
  try {
    await controlledBranches(undefined, { omitStartSignal: "first", onCleanup: (result) => missingSignalCleanup.push(result) });
  } catch (error) {
    if (error instanceof Error) missingSignalError = error.message;
  }

  const unexpectedFailureCleanup: Array<{ settled: boolean; active: number; events: readonly string[] }> = [];
  let unexpectedBranchError = "";
  try {
    await controlledBranches(undefined, { failBranch: "first", onCleanup: (result) => unexpectedFailureCleanup.push(result) });
  } catch (error) {
    if (error instanceof Error) unexpectedBranchError = error.message;
  }

  const assertionCleanup: Array<{ settled: boolean; active: number; events: readonly string[] }> = [];
  let injectedAssertionReachedCaller = false;
  try {
    await controlledBranches(undefined, { failAssertion: true, onCleanup: (result) => assertionCleanup.push(result) });
  } catch (error) {
    injectedAssertionReachedCaller = error instanceof Error && error.message.includes("Injected assertion failure");
  }

  const lateStartCleanup: Array<{ settled: boolean; active: number; events: readonly string[] }> = [];
  let lateStartError = "";
  try {
    await controlledBranches(undefined, { lateStartSignal: "first", onCleanup: (result) => lateStartCleanup.push(result) });
  } catch (error) {
    if (error instanceof Error) lateStartError = error.message;
  }

  const batchCleanup: Array<{ activeInputs: number; activeLeaves: number }> = [];
  let missingBatchStartError = "";
  try {
    await controlledBatchLeaves(2, {
      omitStartIndex: 0,
      lateStartIndex: 0,
      onCleanup: (state) => batchCleanup.push(state),
    });
  } catch (error) {
    if (error instanceof Error) missingBatchStartError = error.message;
  }

  assert.match(missingSignalError, /Timed out waiting for all parallel branch start signals/);
  assert.equal(missingSignalCleanup[0]?.settled, true);
  assert.equal(missingSignalCleanup[0]?.active, 0);
  assert.match(unexpectedBranchError, /Synthetic first branch failure/);
  assert.equal(unexpectedFailureCleanup[0]?.settled, true);
  assert.equal(unexpectedFailureCleanup[0]?.active, 0);
  assert.ok(unexpectedFailureCleanup[0]?.events.includes("second:complete:same input"));
  assert.equal(injectedAssertionReachedCaller, true);
  assert.equal(assertionCleanup[0]?.settled, true);
  assert.equal(assertionCleanup[0]?.active, 0);
  assert.match(lateStartError, /Timed out waiting for all parallel branch start signals/);
  assert.equal(lateStartCleanup[0]?.settled, true);
  assert.equal(lateStartCleanup[0]?.active, 0);
  assert.ok(lateStartCleanup[0]?.events.includes("first:start:same input"));
  assert.ok(lateStartCleanup[0]?.events.includes("first:complete:same input"));
  assert.match(missingBatchStartError, /Timed out waiting for first two batch input starts/);
  assert.equal(batchCleanup[0]?.activeInputs, 0);
  assert.equal(batchCleanup[0]?.activeLeaves, 0);
  return {
    missingStartSignal: { boundedDiagnostic: missingSignalError, cleanupSettled: missingSignalCleanup[0]?.settled, activeAfterCleanup: missingSignalCleanup[0]?.active },
    unexpectedBranchFailure: { errorReachedCaller: unexpectedBranchError.includes("Synthetic first branch failure"), siblingSettled: unexpectedFailureCleanup[0]?.events.includes("second:complete:same input"), cleanupSettled: unexpectedFailureCleanup[0]?.settled, activeAfterCleanup: unexpectedFailureCleanup[0]?.active },
    assertionFailure: { reachedCaller: injectedAssertionReachedCaller, cleanupSettled: assertionCleanup[0]?.settled, activeAfterCleanup: assertionCleanup[0]?.active },
    lateStart: { boundedDiagnostic: lateStartError, startedAfterCleanupBegan: lateStartCleanup[0]?.events.includes("first:start:same input"), completed: lateStartCleanup[0]?.events.includes("first:complete:same input"), cleanupSettled: lateStartCleanup[0]?.settled, activeAfterCleanup: lateStartCleanup[0]?.active },
    batchMissingStartSignal: { boundedDiagnostic: missingBatchStartError, lateInputSettled: batchCleanup[0]?.activeInputs === 0, leavesSettled: batchCleanup[0]?.activeLeaves === 0 },
    timeoutHandlesClearedOnSettlement: true,
    noUnsettledControlledBranches: true,
  };
}

async function nestedConcurrency() {
  let active = 0;
  let maximumLeafActive = 0;
  const leaf = (name: string) => RunnableLambda.from(async (input: string) => {
    active += 1;
    maximumLeafActive = Math.max(maximumLeafActive, active);
    await Promise.resolve();
    active -= 1;
    return `${name}:${input}`;
  });
  const inner = RunnableMap.from({ left: leaf("left"), right: leaf("right") });
  const outer = RunnableMap.from({ a: inner, b: inner });
  const output = await outer.invoke("x", { maxConcurrency: 1 });
  return { output, maximumLeafActive };
}

async function parallelFailure() {
  const siblingGate = deferred<void>();
  const siblingStarted = deferred<void>();
  const siblingSettled = deferred<void>();
  const failure = new Error("synthetic parallel failure");
  const events: string[] = [];
  const good = RunnableLambda.from(async (input: string) => { events.push("good:start"); await Promise.resolve(); events.push("good:complete"); return input; });
  const bad = RunnableLambda.from(async (_input: string) => { events.push("bad:start"); throw failure; });
  const waiting = RunnableLambda.from(async (input: string) => {
    events.push("waiting:start"); siblingStarted.resolve();
    await siblingGate.promise;
    events.push("waiting:complete"); siblingSettled.resolve();
    return input;
  });
  const parallel = RunnableMap.from({ good, bad, waiting });
  let downstreamCalls = 0;
  const downstream = RunnableLambda.from((input: Record<string, string>) => { downstreamCalls += 1; return input; });
  const composed = parallel.pipe(downstream);
  const failedPromise = composed.invoke("input");
  const handled = failedPromise.then(() => ({ ok: true as const }), (error: unknown) => ({ ok: false as const, error }));
  let primaryError: unknown;
  try {
    await boundedWait(siblingStarted.promise, "parallel failure sibling start signal");
    const outcome = await settleOperation(handled, "parallel failure invocation");
    siblingGate.resolve();
    await boundedWait(siblingSettled.promise, "parallel failure sibling settlement");
    return { rejected: !outcome.ok, originalErrorPreserved: !outcome.ok && outcome.error === failure, events, siblingContinued: events.includes("waiting:complete"), downstreamCalls, partialResultReturned: false, retries: 0 };
  } catch (error) {
    primaryError = error;
    throw error;
  } finally {
    siblingGate.resolve();
    siblingStarted.resolve();
    try {
      await settleOperation(Promise.all([handled, siblingSettled.promise]), "parallel failure cleanup");
    } catch (cleanupError) {
      if (primaryError !== undefined) throw new Error("Parallel failure cleanup did not settle.", { cause: cleanupError });
      throw cleanupError;
    }
  }
}

export async function runAdvancedRunnableExperiment() {
  const events: string[] = [];
  let trimCalls = 0;
  const trim = RunnableLambda.from((input: string) => { trimCalls += 1; events.push("trim"); return input.trim(); });
  const uppercase = RunnableLambda.from((input: string) => { events.push("uppercase"); return input.toUpperCase(); });
  const prefix = RunnableLambda.from((input: string) => { events.push("prefix"); return `Result: ${input}`; });
  const pipeChain = trim.pipe(uppercase).pipe(prefix);
  const fromChain = RunnableSequence.from([trim, uppercase, prefix]);
  const before = trimCalls;
  const input = "  learning langchain  ";
  const trimValue = await trim.invoke(input);
  const upperValue = await uppercase.invoke(trimValue);
  const sequential = await prefix.invoke(upperValue);
  const pipeResult = await pipeChain.invoke(input);
  const fromResult = await fromChain.invoke(input);
  const reused = await fromChain.invoke("  second input  ");
  let oneStepRejected = false;
  try {
    // @ts-expect-error The installed public signature requires at least two Runnable-like steps.
    RunnableSequence.from([trim]);
  } catch { oneStepRejected = true; }

  const coercions = {
    syncFunction: await RunnableSequence.from([(value: string) => value.trim(), (value: string) => value.toUpperCase()]).invoke(" x "),
    asyncFunction: await RunnableSequence.from([async (value: string) => value.trim(), (value: string) => value.toUpperCase()]).invoke(" y "),
    objectMapping: await RunnableSequence.from([(value: string) => value, { length: (value: string) => value.length }]).invoke("abc"),
    nestedSequence: await RunnableSequence.from([RunnableSequence.from([(value: string) => value.trim(), (value: string) => value.toUpperCase()]), (value: string) => `!${value}`]).invoke(" z "),
  };

  const branches = { uppercase: RunnableLambda.from((value: string) => value.toUpperCase()), lowercase: RunnableLambda.from((value: string) => value.toLowerCase()), length: RunnableLambda.from((value: string) => value.length) };
  let branchCalls = 0;
  const countedBranches = Object.fromEntries(Object.entries(branches).map(([key, runnable]) => [key, RunnableLambda.from(async (value: string) => { branchCalls += 1; return runnable.invoke(value); })]));
  const parallel = new RunnableParallel({ steps: countedBranches });
  const parallelConstructedCalls = branchCalls;
  const parallelOutput = await parallel.invoke("LangChain");
  const repeatedParallelOutput = await RunnableMap.from(countedBranches).invoke("TypeScript");
  const mappedOutput = await RunnableSequence.from([(value: string) => value, { uppercase: (value: string) => value.toUpperCase(), lowercase: (value: string) => value.toLowerCase(), length: (value: string) => value.length }]).invoke("LangChain");

  const singleUpper = RunnableLambda.from((value: string) => value.toUpperCase());
  const batchUpper = await singleUpper.batch(["react", "typescript", "langchain"]);
  const parallelBatchCounts = { uppercase: 0, lowercase: 0, length: 0 };
  const parallelBatchSteps = Object.fromEntries(Object.entries(branches).map(([key, value]) => [key, RunnableLambda.from(async (input: string) => {
    if (key === "uppercase" || key === "lowercase" || key === "length") parallelBatchCounts[key] += 1;
    return value.invoke(input);
  })]));
  const parallelBatch = await RunnableMap.from(parallelBatchSteps).batch(["LangChain", "React"] , { maxConcurrency: 2 });
  const branchUnbounded = await controlledBranches();
  const branchLimitOne = await controlledBranches(1);
  const topBatchOne = await (async () => {
    const result = await controlledBatchLeaves(1);
    return result;
  })();
  const topBatchTwo = await controlledBatchLeaves(2);
  const nested = await nestedConcurrency();

  const parallelFailureResult = await parallelFailure();

  const pass = new RunnablePassthrough<unknown>();
  const object = { nested: { value: 1 } };
  const array = [object];
  const passedObject = await pass.invoke(object);
  const passedArray = await pass.invoke(array);
  const callbackEvents: string[] = [];
  const callbackPass = new RunnablePassthrough<string>({ func: () => { callbackEvents.push("called"); } });
  const callbackBeforeInvoke = callbackEvents.length;
  await callbackPass.invoke("x");

  const assign = RunnablePassthrough.assign<{ name: string; language: string; nested: { value: number } }, { greeting: string }>({ greeting: RunnableLambda.from((x) => `Hello, ${x.name}!`) });
  const assignInput = { name: "Alex", language: "TypeScript", nested: object.nested };
  const assignOutput = await assign.invoke(assignInput);
  const collision = await RunnablePassthrough.assign<{ name: string; greeting: string }, { greeting: string }>({ greeting: RunnableLambda.from(() => "replacement") }).invoke({ name: "Alex", greeting: "old" });
  const emptyAssignmentInput: Record<string, never> = {};
  const emptyAssignment = await RunnablePassthrough.assign<Record<string, never>, Record<string, never>>({}).invoke(emptyAssignmentInput);
  const independent = await RunnablePassthrough.assign<{ value: number }, { doubled: number; squared: number }>({ doubled: (x) => x.value * 2, squared: (x) => x.value * x.value }).invoke({ value: 5 });
  const dependentSameCall = await RunnablePassthrough.assign<{ value: number; doubled?: number }, { doubled: number; dependent: number }>({ doubled: (x) => x.value * 2, dependent: (x) => (x.doubled ?? Number.NaN) + 1 }).invoke({ value: 5 });
  const sequentialAssignment = await RunnablePassthrough.assign<{ value: number }, { doubled: number }>({ doubled: (x) => x.value * 2 }).pipe(RunnablePassthrough.assign<{ value: number; doubled: number }, { result: number }>({ result: (x) => x.doubled + 1 })).invoke({ value: 5 });

  const configCaptures: unknown[] = [];
  const configStage = (stage: string) => RunnableLambda.from((business: { value: string }, config: Partial<RunnableConfig>) => {
    configCaptures.push({ stage, business, tags: config.tags, metadata: config.metadata });
    return business;
  });
  await configStage("first").pipe(RunnableMap.from({ a: configStage("parallel-a"), nested: RunnableMap.from({ child: configStage("nested-child") }) })).invoke({ value: "separate" }, { tags: ["synthetic-7e"], metadata: { source: "offline" } });
  await RunnablePassthrough.assign<{ value: string }, { added: string }>({ added: RunnableLambda.from((business, config: Partial<RunnableConfig>) => { configCaptures.push({ stage: "assign", business, tags: config.tags, metadata: config.metadata }); return business.value; }) }).invoke({ value: "separate" }, { tags: ["synthetic-7e"], metadata: { source: "offline" } });

  const output = {
    sequence: { explicit: sequential, pipe: pipeResult, from: fromResult, intermediate: [trimValue, upperValue], order: events.slice(0, 3), constructionHadNoCalls: before === 0, trimCallsAfterRuns: trimCalls, reused, runtimeClass: fromChain.constructor.name, oneStepRejected },
    coercion: coercions,
    parallel: { output: parallelOutput, repeated: repeatedParallelOutput, mapOutput: mappedOutput, constructedCalls: parallelConstructedCalls, branchCallsAfterTwoInvokes: branchCalls, parallelClass: parallel.constructor.name, parallelIsMap: parallel instanceof RunnableMap, parallelFromClass: RunnableParallel.from(countedBranches).constructor.name, objectMapClass: RunnableSequence.from([(value: string) => value, countedBranches]).steps[1]?.constructor.name },
    batch: { uppercase: batchUpper, parallel: parallelBatch, parallelBranchInvocations: parallelBatchCounts, topLevelMaxConcurrency1: topBatchOne, topLevelMaxConcurrency2: topBatchTwo },
    branchConcurrency: { single: branchUnbounded, maxConcurrency1: branchLimitOne, nested },
    parallelFailure: parallelFailureResult,
    passthrough: { string: await pass.invoke("x"), number: await pass.invoke(7), objectSameReference: passedObject === object, arraySameReference: passedArray === array, nestedSameReference: passedObject !== null && typeof passedObject === "object" && (passedObject as typeof object).nested === object.nested, callbackBeforeInvoke, callbackAfterInvoke: callbackEvents.length },
    assign: { output: assignOutput, runtimeClass: assign.constructor.name, originalUnchanged: !("greeting" in assignInput), nestedReferencePreserved: assignOutput.nested === assignInput.nested, collision, emptyCreatesCopy: emptyAssignment !== emptyAssignmentInput, emptyOutput: emptyAssignment, independent, dependentSameCall: Number.isFinite(dependentSameCall.dependent) ? dependentSameCall.dependent : "non-finite", sequential: sequentialAssignment, ordinarySpread: { ...assignInput, greeting: "Hello, Alex!" } },
    configuration: { captures: configCaptures, businessInputSeparate: configCaptures.every((capture) => typeof capture === "object" && capture !== null && "business" in capture) },
    externalCalls: { generation: 0, embeddings: 0 },
  };
  assert.equal(output.sequence.pipe, "Result: LEARNING LANGCHAIN");
  assert.deepEqual(output.parallel.output, { uppercase: "LANGCHAIN", lowercase: "langchain", length: 9 });
  assert.equal(output.branchConcurrency.maxConcurrency1.maximumActive, 2);
  assert.equal(output.assign.sequential.result, 11);
  return output;
}

interface BatchProbeOptions {
  readonly omitStartIndex?: number;
  readonly lateStartIndex?: number;
  readonly onCleanup?: (state: { activeInputs: number; activeLeaves: number }) => void;
}

async function controlledBatchLeaves(maxConcurrency: number, options: BatchProbeOptions = {}) {
  let activeInputs = 0;
  let maxActiveInputs = 0;
  let activeLeaves = 0;
  let maxActiveLeaves = 0;
  const gates = [deferred<void>(), deferred<void>(), deferred<void>()];
  const starts = [deferred<void>(), deferred<void>(), deferred<void>()];
  const lateStarts = [deferred<void>(), deferred<void>(), deferred<void>()];
  const leaf = RunnableLambda.from(async (value: string) => { activeLeaves += 1; maxActiveLeaves = Math.max(maxActiveLeaves, activeLeaves); await Promise.resolve(); activeLeaves -= 1; return value.toUpperCase(); });
  const runnable = RunnableMap.from({ a: leaf, b: leaf });
  const wrapped = RunnableLambda.from(async (value: string) => {
    const index = ["one", "two", "three"].indexOf(value);
    if (index === options.lateStartIndex) await lateStarts[index]!.promise;
    activeInputs += 1; maxActiveInputs = Math.max(maxActiveInputs, activeInputs);
    if (index !== options.omitStartIndex) starts[index]!.resolve();
    await gates[index]!.promise;
    const result = await runnable.invoke(value, { maxConcurrency: 1 });
    activeInputs -= 1;
    return result;
  });
  const promise = wrapped.batch(["one", "two", "three"], { maxConcurrency });
  const handled = promise.then((value) => ({ value }), (error: unknown) => ({ error }));
  let primaryError: unknown;
  try {
    if (maxConcurrency === 1) {
      for (let i = 0; i < 3; i += 1) { await boundedWait(starts[i]!.promise, `batch input ${i + 1} start`); gates[i]!.resolve(); }
    } else {
      await boundedWait(Promise.all([starts[0]!.promise, starts[1]!.promise]), "first two batch input starts");
      gates[0]!.resolve(); gates[1]!.resolve();
      await boundedWait(starts[2]!.promise, "third batch input start"); gates[2]!.resolve();
    }
    const result = await settleOperation(handled, "top-level batch");
    if ("error" in result) throw result.error;
    return { results: result.value, maxActiveTopLevelInputs: maxActiveInputs, maxActiveLeafOperations: maxActiveLeaves };
  } catch (error) {
    primaryError = error;
    throw error;
  } finally {
    gates.forEach((gate) => gate.resolve());
    lateStarts.forEach((gate) => gate.resolve());
    starts.forEach((signal) => signal.resolve());
    try {
      await settleOperation(handled, "top-level batch cleanup");
      options.onCleanup?.({ activeInputs, activeLeaves });
    } catch (cleanupError) {
      options.onCleanup?.({ activeInputs, activeLeaves });
      if (primaryError !== undefined) throw new Error("Controlled batch cleanup did not settle.", { cause: cleanupError });
      throw cleanupError;
    }
  }
}

async function main() {
  const result = await runAdvancedRunnableExperiment();
  const faultInjection = await runConcurrencyFaultInjection();
  assert.equal(result.sequence.from, "Result: LEARNING LANGCHAIN");
  console.log("Advanced Runnable composition offline experiment");
  console.log(`Sequence: ${JSON.stringify(result.sequence)}`);
  console.log(`Coercion: ${JSON.stringify(result.coercion)}`);
  console.log(`Parallel/map: ${JSON.stringify(result.parallel)}`);
  console.log(`Batch and branch concurrency: ${JSON.stringify({ batch: result.batch, branches: result.branchConcurrency })}`);
  console.log(`Parallel failure: ${JSON.stringify(result.parallelFailure)}`);
  console.log(`Controlled wait fault injection and cleanup: ${JSON.stringify(faultInjection)}`);
  console.log(`Passthrough/assign/config: ${JSON.stringify({ passthrough: result.passthrough, assign: result.assign, configuration: result.configuration })}`);
  console.log("No model or embedding providers are initialized.");
}

const invokedPath = process.argv[1] ? path.resolve(process.argv[1]) : "";
if (invokedPath === fileURLToPath(import.meta.url)) {
  main().catch(() => { console.error("Advanced Runnable experiment failed; details were omitted."); process.exitCode = 1; });
}
