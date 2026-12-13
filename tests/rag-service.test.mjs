import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { Document } from '@langchain/core/documents';
import { ChatGoogleGenerativeAI } from '@langchain/google-genai';
import { createRetriever } from '../dist/retrieval-service.js';
import { initializeKnowledgeBase } from '../dist/knowledge-base.js';
import { ANSWER_PROMPT, ANSWER_SYSTEM_INSTRUCTIONS, createRagService, createStructuredAnswerRunnable, DOCUMENTATION_NOT_FOUND, RagServiceError } from '../dist/rag-service.js';
import { OutputParserException } from '@langchain/core/output_parsers';
import { createRetrievalIntegrationProviders, RETRIEVAL_INTEGRATION_QUESTIONS } from '../dist/experiments/retrieval-integration-experiment.js';

const fixtureDirectory = fileURLToPath(new URL('./fixtures/synthetic-layout-docs/', import.meta.url));

function document(pageContent = 'Grid tracks can use fixed lengths or flexible fractions.', source = 'grid-layout.md') {
  return new Document({
    pageContent,
    metadata: { source, title: 'Grid layout', headingPath: ['Choosing track sizes'], chunkIndex: 0, partIndex: 0, partCount: 1 },
  });
}

function serviceWith({ documents = [document()], generated = { status: 'answered', answer: 'Flexible tracks share remaining space [S1].', citations: ['S1'] }, maxContextChars } = {}) {
  const counts = { retrieval: 0, generation: 0 };
  const inputs = [];
  const service = createRagService({
    retriever: { async invoke() { counts.retrieval += 1; return documents; } },
    async generate(input) { counts.generation += 1; inputs.push(input); return generated; },
    ...(maxContextChars === undefined ? {} : { maxContextChars }),
  });
  return { service, counts, inputs };
}

test('installed Gemini model accepts the direct Zod schema through withStructuredOutput without invoking it', () => {
  const model = new ChatGoogleGenerativeAI({ model: 'gemini-3.5-flash-lite', apiKey: 'offline-synthetic-key-not-valid' });
  const runnable = createStructuredAnswerRunnable(model);
  assert.equal(typeof runnable.invoke, 'function');
});
test('answered responses validate and resolve citations to included source paths and headings', async () => {
  const { service, counts } = serviceWith();
  const result = await service.ask('How do flexible grid tracks work?');
  assert.equal(result.status, 'answered');
  assert.equal(result.answer, 'Flexible tracks share remaining space [S1].');
  assert.deepEqual(result.citations, [{ id: 'S1', source: 'grid-layout.md', title: 'Grid layout', headingPath: ['Choosing track sizes'] }]);
  assert.deepEqual(counts, { retrieval: 1, generation: 1 });
});

test('answer instructions request useful Tailwind code examples, partial answers, and preserved Markdown', async () => {
  assert.match(ANSWER_SYSTEM_INSTRUCTIONS, /HTML, CSS, and Tailwind CSS/);
  assert.match(ANSWER_SYSTEM_INSTRUCTIONS, /Do not invent utility classes/);
  assert.match(ANSWER_SYSTEM_INSTRUCTIONS, /fenced code blocks/);
  assert.match(ANSWER_SYSTEM_INSTRUCTIONS, /answer that part and clearly identify the limitation/);
  assert.match(ANSWER_SYSTEM_INSTRUCTIONS, /not_found only when no meaningful part can be answered/);
  assert.deepEqual(ANSWER_PROMPT.inputVariables.sort(), ['context', 'question']);
  const markdown = 'Use `grid-cols-2` when documented.\n\n```html\n<div class="grid grid-cols-2">...</div>\n``` [S1]';
  const { service } = serviceWith({ generated: { status: 'answered', answer: markdown, citations: ['S1'] } });
  assert.equal((await service.ask('Show me a grid')).answer, markdown);
  const partial = 'Grid uses rows and columns [S1]. The supplied notes do not specify browser support details.';
  const partialService = serviceWith({ generated: { status: 'answered', answer: partial, citations: ['S1'] } }).service;
  assert.equal((await partialService.ask('Explain Grid and browser support')).status, 'answered');
  assert.equal((await partialService.ask('Explain Grid and browser support')).answer, partial);
});

test('debug diagnostics reuse one retrieval and expose local scores, selected and excluded blocks', async () => {
  const docs = [document(), document('A second independent grid detail.')];
  const counts = { retrieval: 0, scorePass: 0, generation: 0 };
  const service = createRagService({
    retriever: { async invoke() { counts.retrieval += 1; return docs; } },
    async generate() { counts.generation += 1; return { status: 'answered', answer: 'Grid detail [S1].', citations: ['S1'] }; },
    maxContextChars: 220,
    debug: true,
    similarityScores(found) { counts.scorePass += 1; assert.equal(found.length, 2); return [0.91, 0.72]; },
  });
  const result = await service.ask('Show grid');
  assert.deepEqual(counts, { retrieval: 1, scorePass: 1, generation: 1 });
  assert.deepEqual(result.debug.retrieved.map(({ similarity }) => similarity), [0.91, 0.72]);
  assert.equal(result.debug.included.length, result.stats.includedDocuments);
  assert.equal(result.debug.retrievalDurationMs >= 0, true);
  assert.equal(result.debug.generationDurationMs >= 0, true);
});

test('official source URLs are resolved by the application, never generated by the model', async () => {
  const { service } = (() => {
    const generated = { status: 'answered', answer: 'Use documented grid behavior [S1].', citations: ['S1'] };
    const service = createRagService({
      retriever: { async invoke() { return [document()]; } },
      async generate() { return generated; },
      resolveSourceUrl: () => 'https://github.com/tailwindlabs/tailwindcss.com/blob/pinned/src/docs/grid-template-columns.mdx',
    });
    return { service };
  })();
  const result = await service.ask('Grid?');
  assert.equal(result.citations[0].url, 'https://github.com/tailwindlabs/tailwindcss.com/blob/pinned/src/docs/grid-template-columns.mdx');
});

test('duplicate citation identifiers are returned once in first-use order', async () => {
  const docs = [document(), document('Grid gaps create space between items.', 'grid-layout.md')];
  docs[1].metadata.headingPath = ['Grid spacing'];
  const { service } = serviceWith({ documents: docs, generated: { status: 'answered', answer: 'Grid guidance [S1].', citations: ['S1', 'S1', 'S2', 'S2'] } });
  const result = await service.ask('How do tracks and gaps work?');
  assert.deepEqual(result.citations.map(({ id }) => id), ['S1', 'S2']);
});

test('unknown, blank, and not-found citations are rejected rather than repaired', async (t) => {
  for (const generated of [
    { status: 'answered', answer: 'Answer [S2].', citations: ['S2'] },
    { status: 'answered', answer: 'Answer [S9].', citations: ['S1'] },
    { status: 'answered', answer: 'Answer [S1].', citations: [] },
    { status: 'answered', answer: 'Answer.', citations: [' '] },
    { status: 'not_found', answer: 'Anything', citations: ['S1'] },
    { status: 'answered', answer: '   ', citations: ['S1'] },
    { status: 'answered', answer: 'Answer.', citations: [] },
  ]) {
    await t.test(JSON.stringify(generated), async () => {
      const { service } = serviceWith({ generated });
      await assert.rejects(service.ask('Question'), RagServiceError);
    });
  }
});

test('not_found output returns one consistent abstention and no citations', async () => {
  const { service } = serviceWith({ generated: { status: 'not_found', answer: 'The model wrote a different abstention.', citations: [] } });
  const result = await service.ask('Question');
  assert.deepEqual({ status: result.status, answer: result.answer, citations: result.citations }, {
    status: 'not_found', answer: DOCUMENTATION_NOT_FOUND, citations: [],
  });
});

test('empty retrieval, positive-budget exclusion, and zero budget skip generation', async (t) => {
  for (const scenario of [
    { name: 'empty retrieval', documents: [], maxContextChars: undefined, retrieved: 0 },
    { name: 'positive budget exclusion', documents: [document()], maxContextChars: 1, retrieved: 1 },
    { name: 'zero budget', documents: [document()], maxContextChars: 0, retrieved: 1 },
  ]) {
    await t.test(scenario.name, async () => {
      const { service, counts } = serviceWith(scenario);
      const result = await service.ask('Question');
      assert.equal(result.status, 'not_found');
      assert.equal(result.answer, DOCUMENTATION_NOT_FOUND);
      assert.deepEqual(result.citations, []);
      assert.equal(result.stats.retrievedDocuments, scenario.retrieved);
      assert.equal(result.stats.contextChars, 0);
      assert.deepEqual(counts, { retrieval: 1, generation: 0 });
    });
  }
});

test('question validation happens before retrieval and preserves accepted whitespace', async () => {
  const { service, counts } = serviceWith();
  await assert.rejects(service.ask('   '), (error) => error instanceof RagServiceError && error.code === 'INVALID_QUESTION');
  assert.equal(counts.retrieval, 0);

  const result = await service.ask('  Keep this question exactly  ');
  assert.equal(result.question, '  Keep this question exactly  ');
  await assert.rejects(service.ask('x'.repeat(2001)), (error) => error instanceof RagServiceError && error.code === 'INVALID_QUESTION');
  assert.equal(counts.retrieval, 1);
});

test('retrieval and provider errors remain technical errors with safe, status-aware messages', async () => {
  const secretLike = new Error('private provider response and key-shaped details');
  const retrieval = createRagService({ retriever: { async invoke() { throw secretLike; } }, async generate() { throw new Error('must skip'); } });
  await assert.rejects(retrieval.ask('Q'), (error) => error.code === 'RETRIEVAL_FAILED' && !error.message.includes('private'));

  const generation = createRagService({ retriever: { async invoke() { return [document()]; } }, async generate() { throw secretLike; } });
  await assert.rejects(generation.ask('Q'), (error) => error.code === 'GENERATION_FAILED' && !error.message.includes('private'));

  for (const [status, fragment] of [[401, 'credentials'], [429, 'quota'], [503, 'temporarily unavailable']]) {
    const providerError = Object.assign(new Error('do not disclose provider payload'), { status });
    const service = createRagService({ retriever: { async invoke() { return [document()]; } }, async generate() { throw providerError; } });
    await assert.rejects(service.ask('Q'), (error) => error.code === 'GENERATION_FAILED' && error.message.includes(fragment) && !error.message.includes('payload'));
  }
  const networkError = Object.assign(new Error('raw network provider detail'), { code: 'ETIMEDOUT' });
  const networkService = createRagService({ retriever: { async invoke() { return [document()]; } }, async generate() { throw networkError; } });
  await assert.rejects(networkService.ask('Q'), (error) => error.code === 'GENERATION_FAILED' && error.message.includes('network connection') && !error.message.includes('raw'));
});

test('malformed structured output rejects at the runtime schema boundary', async () => {
  const { service } = serviceWith({ generated: { status: 'answered', answer: 'x', citations: ['S1'], unexpected: 'field' } });
  await assert.rejects(service.ask('Q'), (error) => error instanceof RagServiceError && error.code === 'RESPONSE_SCHEMA_FAILED');
});

test('native structured-output parser failures remain distinct from provider errors', async () => {
  const failing = createRagService({
    retriever: { async invoke() { return [document()]; } },
    async generate() { throw new OutputParserException('private parser details'); },
  });
  await assert.rejects(failing.ask('Q'), (error) => error instanceof RagServiceError && error.code === 'STRUCTURED_OUTPUT_FAILED' && !error.message.includes('private'));
});

test('synthetic knowledge base is embedded once and repeated questions make one query each', async () => {
  const { documentProvider, queryProvider } = createRetrievalIntegrationProviders();
  const initialized = await initializeKnowledgeBase(fixtureDirectory, {
    documentEmbeddingProvider: documentProvider,
    queryEmbeddingProvider: queryProvider,
    expectedDimensions: 4,
  });
  assert.equal(initialized.stats.loadedFileCount, 4);
  assert.equal(initialized.stats.finalChunkCount, 12);
  const storeBefore = initialized.store.memoryVectors.map((entry) => ({ id: entry.id, content: entry.content, metadata: structuredClone(entry.metadata), embedding: [...entry.embedding] }));
  let generationCalls = 0;
  const service = createRagService({
    retriever: createRetriever(initialized.store, { searchType: 'similarity', k: 4 }),
    async generate() { generationCalls += 1; return { status: 'answered', answer: 'Synthetic answer [S1].', citations: ['S1'] }; },
  });
  const question = RETRIEVAL_INTEGRATION_QUESTIONS.layout;
  const first = await service.ask(question);
  const firstSnapshot = structuredClone(first);
  const second = await service.ask(question);
  assert.deepEqual(first, firstSnapshot);
  assert.equal(second.question, question);
  assert.equal(documentProvider.calls, 1);
  assert.equal(queryProvider.queryCalls, 2);
  assert.equal(generationCalls, 2);
  assert.deepEqual(initialized.store.memoryVectors.map((entry) => ({ id: entry.id, content: entry.content, metadata: structuredClone(entry.metadata), embedding: [...entry.embedding] })), storeBefore);
});
