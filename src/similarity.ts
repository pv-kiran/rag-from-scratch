import { calculateVectorMagnitude, validateEmbeddingVectors } from "./vector-utils.js";

export interface DocumentSimilarity {
  documentIndex: number;
  text: string;
  cosineSimilarity: number;
  dotProduct: number;
  euclideanDistance: number;
}

function validateVectorPair(left: readonly number[], right: readonly number[]): void {
  validateEmbeddingVectors([left, right], 2);
}

export function dotProduct(left: readonly number[], right: readonly number[]): number {
  validateVectorPair(left, right);
  return left.reduce((sum, value, index) => sum + value * (right[index] ?? 0), 0);
}

export function cosineSimilarity(left: readonly number[], right: readonly number[]): number {
  validateVectorPair(left, right);

  const leftMagnitude = calculateVectorMagnitude(left);
  const rightMagnitude = calculateVectorMagnitude(right);
  if (leftMagnitude === 0 || rightMagnitude === 0) {
    throw new Error("Cosine similarity is undefined for zero-magnitude vectors.");
  }

  const similarity = left.reduce(
    (sum, value, index) => sum + (value / leftMagnitude) * ((right[index] ?? 0) / rightMagnitude),
    0,
  );
  return Math.max(-1, Math.min(1, similarity));
}

export function euclideanDistance(left: readonly number[], right: readonly number[]): number {
  validateVectorPair(left, right);
  let squaredDistance = 0;

  for (let index = 0; index < left.length; index += 1) {
    const difference = (left[index] ?? 0) - (right[index] ?? 0);
    squaredDistance += difference * difference;
  }

  return Math.sqrt(squaredDistance);
}

export function rankDocumentsByCosineSimilarity(
  documentTexts: readonly string[],
  documentVectors: readonly (readonly number[])[],
  queryVector: readonly number[],
  k: number,
): DocumentSimilarity[] {
  if (!Number.isInteger(k) || k <= 0) {
    throw new Error("K must be a positive integer.");
  }

  if (documentTexts.length !== documentVectors.length) {
    throw new Error("Document count must match document vector count.");
  }

  validateEmbeddingVectors([...documentVectors, queryVector], documentVectors.length + 1);
  const queryMagnitude = calculateVectorMagnitude(queryVector);
  if (queryMagnitude === 0) {
    throw new Error("Cosine similarity is undefined for zero-magnitude vectors.");
  }

  const ranked = documentTexts.map((text, documentIndex): DocumentSimilarity => {
    const vector = documentVectors[documentIndex];
    if (!vector) {
      throw new Error(`Missing vector for document at index ${documentIndex}.`);
    }

    const dot = vector.reduce((sum, value, index) => sum + value * (queryVector[index] ?? 0), 0);
    const documentMagnitude = calculateVectorMagnitude(vector);
    if (documentMagnitude === 0 || queryMagnitude === 0) {
      throw new Error("Cosine similarity is undefined for zero-magnitude vectors.");
    }

    let squaredDistance = 0;
    for (let index = 0; index < vector.length; index += 1) {
      const difference = (vector[index] ?? 0) - (queryVector[index] ?? 0);
      squaredDistance += difference * difference;
    }

    const rawCosineSimilarity = vector.reduce(
      (sum, value, index) =>
        sum + (value / documentMagnitude) * ((queryVector[index] ?? 0) / queryMagnitude),
      0,
    );
    return {
      documentIndex,
      text,
      cosineSimilarity: Math.max(-1, Math.min(1, rawCosineSimilarity)),
      dotProduct: dot,
      euclideanDistance: Math.sqrt(squaredDistance),
    };
  });

  return ranked
    .sort((left, right) => {
      const scoreDifference = right.cosineSimilarity - left.cosineSimilarity;
      return scoreDifference === 0 ? left.documentIndex - right.documentIndex : scoreDifference;
    })
    .slice(0, k);
}
