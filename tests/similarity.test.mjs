import assert from "node:assert/strict";
import test from "node:test";
import {
  cosineSimilarity,
  dotProduct,
  euclideanDistance,
  rankDocumentsByCosineSimilarity,
} from "../dist/similarity.js";

const TOLERANCE = 1e-12;

function assertClose(actual, expected, tolerance = TOLERANCE) {
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} differs from ${expected}`);
}

test("cosine similarity handles identical, orthogonal, opposite and scaled parallel vectors", () => {
  assertClose(cosineSimilarity([2, 3], [2, 3]), 1);
  assertClose(cosineSimilarity([1, 0], [0, 1]), 0);
  assertClose(cosineSimilarity([1, 0], [-1, 0]), -1);
  assertClose(cosineSimilarity([1, 2], [3, 6]), 1);
});

test("dot product and Euclidean distance return known values", () => {
  assert.equal(dotProduct([1, 2, 3], [4, -5, 6]), 12);
  assertClose(euclideanDistance([1, 2], [4, 6]), 5);
});

test("cosine similarity equals dot product for unit vectors within tolerance", () => {
  const left = [1 / Math.sqrt(2), 1 / Math.sqrt(2)];
  const right = [1, 0];
  assertClose(cosineSimilarity(left, right), dotProduct(left, right));
});

test("math functions reject empty vectors, dimension mismatches and non-finite values", () => {
  for (const operation of [dotProduct, cosineSimilarity, euclideanDistance]) {
    assert.throws(() => operation([], []), /at least one value/);
    assert.throws(() => operation([1], [1, 2]), /inconsistent dimensions/);
    assert.throws(() => operation([1, Number.POSITIVE_INFINITY], [1, 2]), /finite numbers/);
  }
});

test("dot product and Euclidean distance allow zero vectors, but cosine rejects them", () => {
  assert.equal(dotProduct([0, 0], [3, 4]), 0);
  assert.equal(euclideanDistance([0, 0], [3, 4]), 5);
  assert.throws(() => cosineSimilarity([0, 0], [3, 4]), /zero-magnitude/);
});

test("ranking returns cosine order, all metric scores and a Top-K selection", () => {
  const texts = ["orthogonal", "parallel", "opposite", "diagonal"];
  const vectors = [[0, 1], [2, 0], [-1, 0], [1, 1]];
  const results = rankDocumentsByCosineSimilarity(texts, vectors, [1, 0], 2);

  assert.deepEqual(results.map((result) => result.documentIndex), [1, 3]);
  assert.equal(results[0]?.text, "parallel");
  assertClose(results[0]?.cosineSimilarity ?? 0, 1);
  assert.equal(results[0]?.dotProduct, 2);
  assertClose(results[0]?.euclideanDistance ?? 0, 1);
});

test("ranking validates counts and K, handles empty collections and caps large K", () => {
  assert.throws(() => rankDocumentsByCosineSimilarity(["one"], [], [1], 1), /count must match/);
  assert.throws(() => rankDocumentsByCosineSimilarity([], [], [1], 0), /positive integer/);
  assert.throws(() => rankDocumentsByCosineSimilarity([], [], [1], 1.5), /positive integer/);
  assert.deepEqual(rankDocumentsByCosineSimilarity([], [], [1, 2], 3), []);
  assert.throws(() => rankDocumentsByCosineSimilarity([], [], [0, 0], 3), /zero-magnitude/);
  assert.equal(rankDocumentsByCosineSimilarity(["one"], [[1]], [1], 5).length, 1);
});

test("ties preserve original document index and inputs remain unchanged", () => {
  const texts = Object.freeze(["first", "second", "third"]);
  const vectors = Object.freeze([
    Object.freeze([1, 0]),
    Object.freeze([2, 0]),
    Object.freeze([0, 1]),
  ]);
  const query = Object.freeze([1, 0]);
  const before = JSON.stringify({ texts, vectors, query });

  const results = rankDocumentsByCosineSimilarity(texts, vectors, query, 3);

  assert.deepEqual(results.map((result) => result.documentIndex), [0, 1, 2]);
  assert.equal(JSON.stringify({ texts, vectors, query }), before);
});
