import assert from "node:assert/strict";
import test from "node:test";
import {
  calculateVectorMagnitude,
  requireGoogleApiKey,
  validateEmbeddingVectors,
} from "../dist/embeddings.js";

test("missing API key produces a clear configuration error", () => {
  assert.throws(() => requireGoogleApiKey(undefined), /GOOGLE_API_KEY is not configured/);
  assert.throws(() => requireGoogleApiKey(""), /GOOGLE_API_KEY is not configured/);
});

test("vector validation checks count, dimensions and finite values", () => {
  assert.equal(validateEmbeddingVectors([[1, 2], [3, 4]], 2), 2);
  assert.equal(validateEmbeddingVectors([], 0), 0);
  assert.throws(() => validateEmbeddingVectors([[1]], 2), /Expected 2 vectors/);
  assert.throws(() => validateEmbeddingVectors([[1], [2, 3]], 2), /inconsistent dimensions/);
  assert.throws(() => validateEmbeddingVectors([[Number.NaN]], 1), /finite numbers/);
});

test("vector magnitude is the Euclidean norm", () => {
  assert.equal(calculateVectorMagnitude([3, 4]), 5);
  assert.throws(() => calculateVectorMagnitude([]), /non-empty vector/);
});
