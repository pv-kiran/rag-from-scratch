import assert from 'node:assert/strict';
import test from 'node:test';
import { AIMessage, AIMessageChunk } from '@langchain/core/messages';
import { StringOutputParser, BaseOutputParser } from '@langchain/core/output_parsers';
import { RunnableLambda } from '@langchain/core/runnables';
import { runOutputParserExperiment } from '../dist/experiments/output-parser-experiment.js';

test('StringOutputParser handles the approved synthetic text and structured-message cases', async () => {
  const result = await runOutputParserExperiment();
  assert.equal(result.exportName, 'StringOutputParser');
  assert.equal(result.internalName, 'StrOutputParser');
  assert.equal(result.outputs.plain, 'CSS Grid creates two-dimensional layouts.');
  assert.equal(result.outputs.empty, '');
  assert.equal(result.outputs.whitespace, '  preserve these spaces  ');
  assert.equal(result.outputs.multiline, 'first line\nsecond line');
  assert.equal(result.outputs.blocks, 'firstsecond');
  assert.equal(result.outputs.toolCall, 'The visible text is retained.');
  assert.equal(result.outputs.reasoning, '');
  assert.deepEqual(result.outputs.imageParser, { fulfilled: false, errorName: 'Error' });
  assert.deepEqual(result.invocationAccounting, {
    messageInvokeAttempts: 8,
    stringParseAttempts: 1,
    composedRunnableInputs: 1,
    batchInputs: 3,
    transformedChunks: 2,
    totalParseOperations: 15,
    fulfilled: 14,
    rejected: 1,
  });
  assert.equal(result.runnable.syntheticChunkTransform.length, 2);
  assert.deepEqual(result.runnable.syntheticChunkTransform, ['one', ' two']);
});

test('direct content, text accessor, invoke(message), and parse(text) are not universally interchangeable', async () => {
  const parser = new StringOutputParser();
  const plain = new AIMessage('  exact text  ');
  assert.equal(plain.content, plain.text);
  assert.equal(await parser.invoke(plain), plain.text);
  assert.equal(await parser.parse(plain.text), plain.text);

  const blocks = new AIMessage({ content: [
    { type: 'text', text: 'alpha' },
    { type: 'text', text: 'beta' },
  ] });
  assert.deepEqual(blocks.content, [
    { type: 'text', text: 'alpha' },
    { type: 'text', text: 'beta' },
  ]);
  assert.equal(blocks.text, 'alphabeta');
  assert.equal(await parser.invoke(blocks), 'alphabeta');

  const tool = new AIMessage({ content: 'visible', tool_calls: [{ id: 't1', name: 'synthetic', args: {}, type: 'tool_call' }] });
  assert.equal(await parser.invoke(tool), 'visible');
  assert.equal((await parser.invoke(tool)).includes('synthetic'), false);

  const image = new AIMessage({ content: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,AA==' } }] });
  assert.equal(image.text, '');
  await assert.rejects(parser.invoke(image), /multimodal/);
  assert.equal(await parser.parse(''), '');
});

test('parser participates in Runnable invoke, batch, and pipe with ordered outputs', async () => {
  const parser = new StringOutputParser();
  assert.ok(parser instanceof BaseOutputParser);
  const batch = await parser.batch([new AIMessage('A'), new AIMessage(''), new AIMessage(' C ')]);
  assert.deepEqual(batch, ['A', '', ' C ']);
  const chained = await RunnableLambda.from((message) => message).pipe(parser).invoke(new AIMessage('parsed'));
  assert.equal(chained, 'parsed');
});

test('unsupported JavaScript runtime values reject without weakening the TypeScript contract', async () => {
  const parser = new StringOutputParser();
  for (const value of [null, 5, {}, ['text']]) {
    await assert.rejects(parser.invoke(value));
  }
});

test('stream transform maps synthetic AIMessageChunks separately; this is not model token streaming', async () => {
  const parser = new StringOutputParser();
  async function* chunks() {
    yield new AIMessageChunk('one');
    yield new AIMessageChunk(' two');
  }
  const actual = [];
  for await (const value of parser.transform(chunks(), {})) actual.push(value);
  assert.deepEqual(actual, ['one', ' two']);
});
