export function validateEmbeddingVectors(
  vectors: readonly (readonly number[])[],
  expectedCount: number,
): number {
  if (!Number.isInteger(expectedCount) || expectedCount < 0) {
    throw new Error("Expected vector count must be a non-negative integer.");
  }

  if (vectors.length !== expectedCount) {
    throw new Error(`Expected ${expectedCount} vectors but received ${vectors.length}.`);
  }

  if (vectors.length === 0) {
    return 0;
  }

  const dimensions = vectors[0]?.length ?? 0;
  if (dimensions === 0) {
    throw new Error("Embedding vectors must contain at least one value.");
  }

  for (const vector of vectors) {
    if (vector.length !== dimensions) {
      throw new Error("Embedding vectors have inconsistent dimensions.");
    }

    if (!vector.every(Number.isFinite)) {
      throw new Error("Embedding vectors must contain only finite numbers.");
    }
  }

  return dimensions;
}

export function calculateVectorMagnitude(vector: readonly number[]): number {
  if (vector.length === 0 || !vector.every(Number.isFinite)) {
    throw new Error("Vector magnitude requires a non-empty vector of finite numbers.");
  }

  return vector.reduce((magnitude, value) => Math.hypot(magnitude, value), 0);
}
