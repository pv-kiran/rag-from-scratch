import assert from 'node:assert/strict';
import test from 'node:test';
import {
  RunnableAssign,
  RunnableLambda,
  RunnableMap,
  RunnableParallel,
  RunnablePassthrough,
  RunnableSequence,
} from '@langchain/core/runnables';
import { runAdvancedRunnableExperiment } from '../dist/experiments/advanced-runnable-experiment.js';

test('sequences, coercion and named branches match the independently expected outputs', async () => {
  const result = await runAdvancedRunnableExperiment();
  assert.equal(result.sequence.explicit, 'Result: LEARNING LANGCHAIN');
  assert.equal(result.sequence.pipe, result.sequence.explicit);
  assert.equal(result.sequence.from, result.sequence.explicit);
  assert.deepEqual(result.sequence.intermediate, ['learning langchain', 'LEARNING LANGCHAIN']);
  assert.deepEqual(result.sequence.order, ['trim', 'uppercase', 'prefix']);
  assert.equal(result.sequence.constructionHadNoCalls, true);
  assert.equal(result.sequence.runtimeClass, 'RunnableSequence');
  assert.equal(result.sequence.oneStepRejected, true);
  assert.equal(result.coercion.syncFunction, 'X');
  assert.equal(result.coercion.asyncFunction, 'Y');
  assert.deepEqual(result.coercion.objectMapping, { length: 3 });
  assert.equal(result.coercion.nestedSequence, '!Z');
  assert.deepEqual(result.parallel.output, { uppercase: 'LANGCHAIN', lowercase: 'langchain', length: 9 });
  assert.equal(result.parallel.parallelIsMap, true);
  assert.equal(result.parallel.parallelFromClass, 'RunnableMap');
  assert.equal(result.parallel.objectMapClass, 'RunnableMap');
});

test('parallel branches finish out of declaration order while preserving keyed results', async () => {
  const result = await runAdvancedRunnableExperiment();
  const run = result.branchConcurrency.single;
  assert.equal(run.maximumActive, 2);
  assert.match(run.completions[0], /^second:complete/);
  assert.deepEqual(run.result, { first: 'first:same input', second: 'second:same input' });
  assert.equal(result.branchConcurrency.maxConcurrency1.maximumActive, 2);
});

test('batch concurrency limits top-level work, not nested branch fan-out', async () => {
  const result = await runAdvancedRunnableExperiment();
  assert.deepEqual(result.batch.uppercase, ['REACT', 'TYPESCRIPT', 'LANGCHAIN']);
  assert.deepEqual(result.batch.parallel.map((item) => item.length), [9, 5]);
  assert.deepEqual(result.batch.parallelBranchInvocations, { uppercase: 2, lowercase: 2, length: 2 });
  assert.equal(result.batch.topLevelMaxConcurrency1.maxActiveTopLevelInputs, 1);
  assert.equal(result.batch.topLevelMaxConcurrency1.maxActiveLeafOperations, 2);
  assert.equal(result.batch.topLevelMaxConcurrency2.maxActiveTopLevelInputs, 2);
  assert.equal(result.batch.topLevelMaxConcurrency2.maxActiveLeafOperations, 4);
  assert.equal(result.branchConcurrency.nested.maximumLeafActive, 4);
});

test('parallel failure rejects by identity, waits for controlled sibling cleanup, and skips downstream', async () => {
  const result = await runAdvancedRunnableExperiment();
  assert.equal(result.parallelFailure.rejected, true);
  assert.equal(result.parallelFailure.originalErrorPreserved, true);
  assert.equal(result.parallelFailure.siblingContinued, true);
  assert.equal(result.parallelFailure.partialResultReturned, false);
  assert.equal(result.parallelFailure.downstreamCalls, 0);
  assert.equal(result.parallelFailure.retries, 0);
});

test('passthrough preserves references and assign shallowly merges without mutating input', async () => {
  const result = await runAdvancedRunnableExperiment();
  assert.equal(result.passthrough.objectSameReference, true);
  assert.equal(result.passthrough.arraySameReference, true);
  assert.equal(result.passthrough.nestedSameReference, true);
  assert.equal(result.passthrough.callbackBeforeInvoke, 0);
  assert.equal(result.passthrough.callbackAfterInvoke, 1);
  assert.equal(result.assign.runtimeClass, 'RunnableAssign');
  assert.equal(result.assign.output.greeting, 'Hello, Alex!');
  assert.equal(result.assign.output.name, 'Alex');
  assert.equal(result.assign.originalUnchanged, true);
  assert.equal(result.assign.nestedReferencePreserved, true);
  assert.equal(result.assign.collision.greeting, 'replacement');
  assert.equal(result.assign.emptyCreatesCopy, true);
  assert.deepEqual(result.assign.independent, { value: 5, doubled: 10, squared: 25 });
  assert.equal(result.assign.dependentSameCall, 'non-finite');
  assert.deepEqual(result.assign.sequential, { value: 5, doubled: 10, result: 11 });
});

test('execution configuration is forwarded separately from business input', async () => {
  const result = await runAdvancedRunnableExperiment();
  assert.equal(result.configuration.businessInputSeparate, true);
  assert.equal(result.configuration.captures.length, 4);
  assert.ok(result.configuration.captures.some((capture) => capture.stage === 'nested-child'));
  assert.ok(result.configuration.captures.every((capture) => capture.tags[0] === 'synthetic-7e'));
  assert.ok(result.configuration.captures.every((capture) => capture.metadata.source === 'offline'));
});

test('installed runtime coercion rejects invalid mappings and one-step sequences', async () => {
  assert.throws(() => RunnableSequence.from([RunnableLambda.from((value) => value)]), /Expected a Runnable/);
  assert.throws(() => RunnableSequence.from([
    (value) => value,
    { broken: 42 },
  ]), /Expected a Runnable/);
});

test('assign malformed-input runtime behavior is recorded separately from TypeScript contracts', async () => {
  const assign = RunnablePassthrough.assign({ greeting: (input) => `Hello, ${input.name}!` });
  assert.deepEqual(await assign.invoke({ name: 'Alex' }), { name: 'Alex', greeting: 'Hello, Alex!' });
  assert.deepEqual(await assign.invoke('abc'), { 0: 'a', 1: 'b', 2: 'c', greeting: 'Hello, undefined!' });
  assert.deepEqual(await assign.invoke(3), { greeting: 'Hello, undefined!' });
  assert.deepEqual(await assign.invoke([]), { greeting: 'Hello, undefined!' });
  await assert.rejects(assign.invoke(null));
  assert.equal(RunnableParallel.from({ one: (input) => input }).constructor, RunnableMap);
  assert.ok(new RunnableParallel({ steps: { one: (input) => input } }) instanceof RunnableMap);
  assert.ok(RunnableAssign);
});
