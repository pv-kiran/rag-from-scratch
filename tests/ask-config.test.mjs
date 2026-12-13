import assert from 'node:assert/strict';
import test from 'node:test';
import { assertDatasetTransmissionAllowed, resolveAskConfig } from '../dist/ask-config.js';
import { initializeAskService } from '../dist/ask.js';
import { tailwindSourceUrl } from '../dist/tailwind-source-urls.js';

test('synthetic settings preserve current defaults and larger-dataset settings are explicit proposals', () => {
  assert.deepEqual(resolveAskConfig({}), {
    dataset: 'synthetic',
    datasetLabel: 'Synthetic fixture dataset (4 approved files, 12 chunks)',
    topK: 4,
    maxContextChars: 5000,
    maxOutputTokens: 4096,
    debug: false,
  });
  const proposed = resolveAskConfig({ ASK_DATASET: 'tailwind' });
  assert.equal(proposed.topK, 8);
  assert.equal(proposed.maxContextChars, 16000);
  assert.equal(proposed.maxOutputTokens, 4096);
  assert.equal(proposed.debug, false);
});

test('settings reject malformed values and accept a zero context budget', () => {
  assert.equal(resolveAskConfig({ ASK_MAX_CONTEXT_CHARS: '0' }).maxContextChars, 0);
  for (const env of [
    { ASK_DATASET: 'other' },
    { ASK_TOP_K: '0' },
    { ASK_TOP_K: '1.5' },
    { ASK_MAX_CONTEXT_CHARS: '-1' },
    { ASK_MAX_OUTPUT_TOKENS: '65537' },
    { ASK_DEBUG: 'yes' },
  ]) assert.throws(() => resolveAskConfig(env));
});

test('Tailwind dataset selection fails closed before provider construction', async () => {
  const config = resolveAskConfig({ ASK_DATASET: 'tailwind' });
  assert.throws(() => assertDatasetTransmissionAllowed(config), /transmission is disabled/);
  await assert.rejects(initializeAskService(() => {}, config), /transmission is disabled/);
});

test('pinned Tailwind source URL resolver only maps manifest filenames', () => {
  assert.equal(
    tailwindSourceUrl('grid-template-columns.mdx'),
    'https://tailwindcss.com/docs/grid-template-columns',
  );
  assert.equal(tailwindSourceUrl('../secrets.mdx'), undefined);
  assert.equal(tailwindSourceUrl('not-in-manifest.mdx'), undefined);
});
