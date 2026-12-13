import assert from 'node:assert/strict';
import test from 'node:test';
import { runRagPreparationExperiment } from '../dist/experiments/rag-preparation-experiment.js';

test('similarity and MMR preparation preserve the question and complete formatter output', async () => {
  const result = await runRagPreparationExperiment();
  assert.equal(result.primary.queryAttempts, 4);
  assert.equal(result.primary.querySuccesses, 4);
  assert.equal(result.primary.formatterAttempts, 4);
  assert.equal(result.primary.documentEmbeddingCalls, 1);
  for (const strategy of ['similarity', 'mmr']) {
    const comparison = result.primary.comparisons[strategy];
    assert.equal(comparison.deepEqual, true);
    assert.equal(comparison.sequential.question, 'How do I create a responsive grid layout with appropriate spacing?');
    assert.equal(comparison.composed.question, comparison.sequential.question);
    assert.deepEqual(comparison.composed, comparison.sequential);
    assert.equal(comparison.retrievedDocumentsUnchanged, true);
  }
  assert.equal(result.primary.comparisons.similarity.sequential.contextChars, 2718);
  assert.equal(result.primary.comparisons.mmr.sequential.contextChars, 2699);
});

test('default and constrained budgets preserve exclusions and evidence mapping', async () => {
  const result = await runRagPreparationExperiment();
  assert.equal(result.budgets.defaultSimilarityContextChars, 2718);
  assert.equal(result.budgets.defaultMmrContextChars, 2699);
  assert.deepEqual(result.budgets.constrained, {
    contextChars: 1816,
    included: 2,
    excluded: 1,
    remaining: 84,
    firstExcludedBlockChars: 895,
    excludedEvidenceAbsent: true,
    queryCalls: 1,
    formatterAttempts: 1,
  });
});

test('empty retrieval and zero budget remain distinct and preserve exact input', async () => {
  const result = await runRagPreparationExperiment();
  const empty = result.boundaries.emptyRetrieval;
  assert.equal(empty.context, '');
  assert.equal(empty.sources, 0);
  assert.equal(empty.stats.retrievedDocuments, 0);
  assert.equal(empty.stats.excludedDocuments, 0);
  const zero = result.boundaries.zeroBudget;
  assert.equal(zero.context, '');
  assert.equal(zero.sources, 0);
  assert.equal(zero.stats.retrievedDocuments, 3);
  assert.equal(zero.stats.excludedDocuments, 3);
  assert.equal(zero.stats.maxContextChars, 0);
  assert.equal(result.boundaries.localSyntheticContent.question, '  synthetic question  ');
  assert.equal(result.boundaries.localSyntheticContent.exactLiteralPreserved, true);
  assert.equal(result.boundaries.localEmptyContext.context, '');
  assert.equal(result.boundaries.localEmptyContext.question, '  synthetic question  ');
});

test('one retrieval-to-format result is more efficient than three independent branches', async () => {
  const result = await runRagPreparationExperiment();
  assert.deepEqual(result.duplicateRetrieval.inefficientCounts, { query: 3, formatter: 3 });
  assert.deepEqual(result.duplicateRetrieval.efficientCounts, { query: 1, formatter: 1 });
  assert.deepEqual(result.duplicateRetrieval.inefficientKeys, ['context', 'sources', 'stats']);
  assert.equal(result.duplicateRetrieval.valuesAgree, true);
});

test('retrieval and formatter failures propagate without a prepared result or fallback', async () => {
  const result = await runRagPreparationExperiment();
  assert.deepEqual(result.failures.retrieval, {
    originalErrorPreserved: true,
    documentEmbeddingAttemptsIncludingIsolatedInitialization: 1,
    queryAttempts: 1,
    queryRejected: 1,
    formatterAttempts: 0,
    finalTransformCalls: 0,
    retries: 0,
    fallback: false,
  });
  assert.deepEqual(result.failures.formatter, {
    code: 'INVALID_DOCUMENT',
    attempts: 1,
    fulfilled: 0,
    finalTransformCalls: 0,
    rejected: true,
  });
});

test('all new retrieval integration uses synthetic fixtures and leaves stored records intact', async () => {
  const result = await runRagPreparationExperiment();
  assert.deepEqual(result.initialization, {
    fixtureFiles: 4,
    storedRecords: 12,
    documentEmbeddingAttempts: 1,
    documentEmbeddingSuccesses: 1,
    queryAttempts: 0,
  });
  assert.deepEqual(result.construction, { document: 0, query: 0, formatter: 0 });
  assert.equal(result.integrity.storedRecordsUnchanged, true);
  assert.equal(result.integrity.noRealGeneration, true);
  assert.equal(result.integrity.noRealEmbedding, true);
  assert.equal(result.sourceIntegrity.formatterInputChecks, 11);
  assert.equal(result.sourceIntegrity.primarySnapshotsUnchanged, true);
  assert.equal(result.sourceIntegrity.headingPathSourceCopies, true);
  assert.deepEqual(result.invocationAccounting.mainStore, { documentEmbeddingAttempts: 1, queryAttempts: 11, querySuccesses: 11 });
  assert.deepEqual(result.invocationAccounting.isolatedFailureStore, { documentEmbeddingAttempts: 1, queryAttempts: 1, queryRejected: 1 });
  assert.equal(result.invocationAccounting.mainFormatterAttempts, 13);
  assert.equal(result.invocationAccounting.isolatedFailureFormatterAttempts, 1);
  assert.equal(result.invocationAccounting.failedFinalTransforms, 0);
});
