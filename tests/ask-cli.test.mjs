import assert from 'node:assert/strict';
import test from 'node:test';
import { PassThrough } from 'node:stream';
import { runAskCli } from '../dist/ask-cli.js';
import { resolveAskMaxOutputTokens } from '../dist/ask.js';

function streams() {
  const input = new PassThrough();
  const output = new PassThrough();
  const chunks = [];
  output.on('data', (chunk) => chunks.push(chunk.toString()));
  return { input, output, text: () => chunks.join('') };
}

test('CLI initializes once, skips blank input, answers multiple questions, and exits on exit', async () => {
  const io = streams();
  const questions = [];
  let initializations = 0;
  const running = runAskCli({
    ...io,
    async initialize() {
      initializations += 1;
      return { async ask(question) { questions.push(question); return { question, status: 'answered', answer: `Answer for ${question}`, citations: [{ id: 'S1', source: 'grid-layout.md', headingPath: ['Grid'] }], stats: {} }; } };
    },
  });
  io.input.end('\nWhat is a grid?\nHow do gaps work?\nexit\n');
  assert.equal(await running, true);
  assert.equal(initializations, 1);
  assert.deepEqual(questions, ['What is a grid?', 'How do gaps work?']);
  assert.match(io.text(), /Knowledge base ready/);
  assert.match(io.text(), /\[S1\] grid-layout\.md — Grid/);
  assert.match(io.text(), /Goodbye\./);
});

test('CLI preserves nonempty question whitespace, exits on quit, and handles end-of-input', async () => {
  for (const inputText of ['  exact question  \nquit\n', '']) {
    const io = streams();
    const questions = [];
    const running = runAskCli({
      ...io,
      async initialize() { return { async ask(question) { questions.push(question); return { question, status: 'not_found', answer: 'Not found.', citations: [], stats: {} }; } }; },
    });
    io.input.end(inputText);
    assert.equal(await running, true);
    assert.deepEqual(questions, inputText.length === 0 ? [] : ['  exact question  ']);
    assert.match(io.text(), /Goodbye\./);
  }
});

test('CLI recovers after a question error without printing raw provider details', async () => {
  const io = streams();
  let calls = 0;
  const running = runAskCli({
    ...io,
    async initialize() { return { async ask(question) { calls += 1; if (calls === 1) throw new Error('private provider payload'); return { question, status: 'not_found', answer: 'No documentation found.', citations: [], stats: {} }; } }; },
  });
  io.input.end('first\nsecond\nquit\n');
  assert.equal(await running, true);
  assert.equal(calls, 2);
  assert.match(io.text(), /Request failed: The question could not be answered/);
  assert.doesNotMatch(io.text(), /private provider payload/);
  assert.match(io.text(), /No documentation found\./);
});

test('CLI reports a safe startup failure and does not enter the question loop', async () => {
  const io = streams();
  let asks = 0;
  const running = runAskCli({ ...io, async initialize() { throw new Error('secret-shaped provider details'); } });
  io.input.end('question\n');
  assert.equal(await running, false);
  assert.equal(asks, 0);
  assert.match(io.text(), /Startup failed/);
  assert.doesNotMatch(io.text(), /secret-shaped/);
  assert.doesNotMatch(io.text(), /You: /);
});

test('CLI prints retrieval diagnostics only when debug mode is enabled', async () => {
  for (const debug of [false, true]) {
    const io = streams();
    const result = {
      question: 'Q', status: 'answered', answer: 'A [S1]',
      citations: [{ id: 'S1', source: 'grid-layout.md', headingPath: ['Grid'] }],
      stats: {
        retrievedDocuments: 1, includedDocuments: 1, excludedDocuments: 0,
        contextChars: 100, maxContextChars: 5000, remainingContextChars: 4900,
        budgetExhausted: false, exclusions: [],
      },
      debug: {
        retrievalDurationMs: 1.2, generationDurationMs: 2.3,
        retrieved: [{ position: 0, source: 'grid-layout.md', headingPath: ['Grid'], similarity: 0.88 }],
        included: [{ id: 'S1', retrievalPosition: 0, source: 'grid-layout.md', headingPath: ['Grid'] }],
      },
    };
    const running = runAskCli({
      ...io, debug,
      async initialize() { return { async ask() { return result; } }; },
    });
    io.input.end('Q\nexit\n');
    await running;
    assert.equal(io.text().includes('Debug:'), debug);
    assert.equal(io.text().includes('similarity 0.8800'), debug);
    assert.equal(io.text().includes('Context: 1 included'), debug);
  }
});

test('output token setting has a bounded default and rejects malformed values', () => {
  assert.equal(resolveAskMaxOutputTokens(undefined), 4096);
  assert.equal(resolveAskMaxOutputTokens('8192'), 8192);
  assert.throws(() => resolveAskMaxOutputTokens('0'), /between 1 and 65536/);
  assert.throws(() => resolveAskMaxOutputTokens('not-a-number'), /positive integer/);
});
