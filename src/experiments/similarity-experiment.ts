import { performance } from "node:perf_hooks";
import {
  createGoogleEmbeddings,
  EMBEDDING_MODEL,
  TaskType,
  validateEmbeddingVectors,
} from "../embeddings.js";
import {
  rankDocumentsByCosineSimilarity,
  type DocumentSimilarity,
} from "../similarity.js";

const documentTexts = [
  "Tailwind CSS grid layout",
  "Create three equal columns",
  "Change the font size",
  "Use responsive breakpoints",
  "Center elements using flexbox",
];

const queries = [
  "How can I arrange elements in columns?",
  "How do I make text bigger?",
  "How can I change layouts on mobile devices?",
  "What is the capital of Japan?",
];

const SCORE_TOLERANCE = 1e-6;
const RANKING_TIE_TOLERANCE = 1e-9;
type MetricName = "cosineSimilarity" | "dotProduct" | "euclideanDistance";

function rankByMetric(
  results: readonly DocumentSimilarity[],
  metric: MetricName,
  ascending: boolean,
): DocumentSimilarity[] {
  const ordered = [...results].sort((left, right) => {
    const difference = left[metric] - right[metric];
    const scoreOrder = ascending ? difference : -difference;
    return scoreOrder === 0 ? left.documentIndex - right.documentIndex : scoreOrder;
  });
  return ordered;
}

interface MetricRankings {
  cosine: DocumentSimilarity[];
  dotProduct: DocumentSimilarity[];
  euclideanDistance: DocumentSimilarity[];
}

function calculateMetricRankings(results: readonly DocumentSimilarity[]): MetricRankings {
  return {
    cosine: [...results],
    dotProduct: rankByMetric(results, "dotProduct", false),
    euclideanDistance: rankByMetric(results, "euclideanDistance", true),
  };
}

function printRanking(label: string, results: readonly DocumentSimilarity[]): void {
  console.log(`${label}: ${results.map((result) => `#${result.documentIndex + 1}`).join(" > ")}`);
}

function printNearTies(label: string, results: readonly DocumentSimilarity[], metric: MetricName): void {
  const pairs: string[] = [];
  for (let left = 0; left < results.length; left += 1) {
    for (let right = left + 1; right < results.length; right += 1) {
      const first = results[left];
      const second = results[right];
      if (
        first &&
        second &&
        Math.abs(first[metric] - second[metric]) <= RANKING_TIE_TOLERANCE
      ) {
        pairs.push(`#${first.documentIndex + 1}/#${second.documentIndex + 1}`);
      }
    }
  }
  console.log(`${label} near-equal pairs (within tolerance): ${pairs.join(", ") || "none"}`);
}

function printResults(
  results: readonly DocumentSimilarity[],
  metricRankings: MetricRankings,
): void {
  console.log("\nAll documents (ranked by cosine similarity):");
  for (const result of results) {
    console.log(
      `#${result.documentIndex + 1} ${result.text} | cosine=${result.cosineSimilarity.toFixed(8)} | dot=${result.dotProduct.toFixed(8)} | euclidean=${result.euclideanDistance.toFixed(8)}`,
    );
  }

  console.log(`Top-1: #${(results[0]?.documentIndex ?? -1) + 1} ${results[0]?.text ?? "none"}`);
  console.log(
    `Top-3: ${results
      .slice(0, 3)
      .map((result) => `#${result.documentIndex + 1} ${result.text}`)
      .join(" | ")}`,
  );
  printRanking("Cosine order", metricRankings.cosine);
  printRanking("Dot product order", metricRankings.dotProduct);
  printRanking("Euclidean order", metricRankings.euclideanDistance);
  printNearTies("Cosine", metricRankings.cosine, "cosineSimilarity");
  printNearTies("Dot product", metricRankings.dotProduct, "dotProduct");
  printNearTies("Euclidean", metricRankings.euclideanDistance, "euclideanDistance");

  const maximumCosineDotDifference = results.reduce(
    (maximum, result) => Math.max(maximum, Math.abs(result.cosineSimilarity - result.dotProduct)),
    0,
  );
  console.log(
    `Cosine vs dot max absolute difference: ${maximumCosineDotDifference.toExponential(3)} (within ${SCORE_TOLERANCE}: ${maximumCosineDotDifference <= SCORE_TOLERANCE})`,
  );
}

async function runSimilarityExperiment(): Promise<void> {
  const documentEmbeddings = createGoogleEmbeddings(TaskType.RETRIEVAL_DOCUMENT);
  const queryEmbeddings = createGoogleEmbeddings(TaskType.RETRIEVAL_QUERY);

  const documentStart = performance.now();
  const documentVectors = await documentEmbeddings.embedDocuments(documentTexts);
  const documentEmbeddingTimeMs = performance.now() - documentStart;
  validateEmbeddingVectors(documentVectors, documentTexts.length);

  console.log(`Model: ${EMBEDDING_MODEL}`);
  console.log(`Document inputs/vectors: ${documentTexts.length}/${documentVectors.length}`);
  console.log(`Document embedding time: ${documentEmbeddingTimeMs.toFixed(2)} ms`);
  console.log("Document vectors are generated once and reused for each query.");
  console.log("Exact score ties are ordered by original document index; rankings use full precision.");
  console.log(`Near-equal metric scores are reported using absolute tolerance ${RANKING_TIE_TOLERANCE}.`);

  for (const [queryIndex, query] of queries.entries()) {
    const queryStart = performance.now();
    const queryVector = await queryEmbeddings.embedQuery(query);
    const queryEmbeddingTimeMs = performance.now() - queryStart;
    validateEmbeddingVectors([queryVector], 1);

    const rankingStart = performance.now();
    const results = rankDocumentsByCosineSimilarity(
      documentTexts,
      documentVectors,
      queryVector,
      documentTexts.length,
    );
    const metricRankings = calculateMetricRankings(results);
    const localRankingTimeMs = performance.now() - rankingStart;

    console.log(`\nQuery ${String.fromCharCode(65 + queryIndex)}: ${query}`);
    console.log(`Query embedding time: ${queryEmbeddingTimeMs.toFixed(2)} ms`);
    console.log(`Local similarity and ranking time: ${localRankingTimeMs.toFixed(2)} ms`);
    printResults(results, metricRankings);
  }

  console.log("\nScores are similarity/distance measurements, not probabilities or answer-quality estimates.");
}

runSimilarityExperiment().catch((error: unknown) => {
  if (error instanceof Error && error.message.startsWith("GOOGLE_API_KEY is not configured.")) {
    console.error(error.message);
  } else {
    console.error("Similarity experiment failed. Provider details were suppressed to protect credentials.");
  }
  process.exitCode = 1;
});
