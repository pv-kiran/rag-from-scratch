import { performance } from "node:perf_hooks";
import {
  calculateVectorMagnitude,
  createGoogleEmbeddings,
  EMBEDDING_DIMENSIONS,
  EMBEDDING_MODEL,
  TaskType,
  validateEmbeddingVectors,
} from "../embeddings.js";

const sampleDocuments = [
  "Tailwind CSS grid layout",
  "Create three equal columns",
  "Change the font size",
  "Use responsive breakpoints",
  "Center elements using flexbox",
];

const sampleQuery = "How can I arrange elements in columns?";

async function runEmbeddingExperiment(): Promise<void> {
  const documentEmbeddings = createGoogleEmbeddings(TaskType.RETRIEVAL_DOCUMENT);
  const queryEmbeddings = createGoogleEmbeddings(TaskType.RETRIEVAL_QUERY);

  const documentStart = performance.now();
  const documentVectors = await documentEmbeddings.embedDocuments(sampleDocuments);
  const documentTimeMs = performance.now() - documentStart;

  const queryStart = performance.now();
  const queryVector = await queryEmbeddings.embedQuery(sampleQuery);
  const queryTimeMs = performance.now() - queryStart;

  const documentDimensions = validateEmbeddingVectors(documentVectors, sampleDocuments.length);
  const queryDimensions = validateEmbeddingVectors([queryVector], 1);
  if (queryDimensions !== documentDimensions) {
    throw new Error("Query vector dimensions do not match document vector dimensions.");
  }

  const allFinite = [...documentVectors, queryVector].every((vector) => vector.every(Number.isFinite));
  const allDimensionsConsistent =
    documentDimensions === EMBEDDING_DIMENSIONS && queryDimensions === documentDimensions;

  console.log(`Model: ${EMBEDDING_MODEL}`);
  console.log(`Input documents: ${sampleDocuments.length}`);
  console.log(`Returned document vectors: ${documentVectors.length}`);
  console.log(`Dimensions per vector: ${documentDimensions}`);
  console.log(`All vector values are finite: ${allFinite}`);
  console.log(`All vectors have consistent dimensions: ${allDimensionsConsistent}`);
  console.log(`Document embedding time: ${documentTimeMs.toFixed(2)} ms`);
  console.log(`Query embedding time: ${queryTimeMs.toFixed(2)} ms`);

  sampleDocuments.forEach((text, index) => {
    const vector = documentVectors[index];
    if (!vector) {
      throw new Error(`No vector returned for sample document ${index + 1}.`);
    }

    console.log(`\nDocument ${index + 1}: ${text}`);
    console.log(`First eight values: ${JSON.stringify(vector.slice(0, 8))}`);
    console.log(`Magnitude: ${calculateVectorMagnitude(vector).toFixed(6)}`);
  });

  console.log(`\nQuery: ${sampleQuery}`);
  console.log(`First eight values: ${JSON.stringify(queryVector.slice(0, 8))}`);
  console.log(`Magnitude: ${calculateVectorMagnitude(queryVector).toFixed(6)}`);
}

runEmbeddingExperiment().catch((error: unknown) => {
  if (error instanceof Error && error.message.startsWith("GOOGLE_API_KEY is not configured.")) {
    console.error(error.message);
  } else {
    console.error("Embedding experiment failed. Provider details were suppressed to protect credentials.");
  }
  process.exitCode = 1;
});
