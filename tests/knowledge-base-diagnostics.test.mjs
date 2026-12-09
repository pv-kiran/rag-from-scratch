import assert from "node:assert/strict";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { Document } from "@langchain/core/documents";
import { embedDocumentsInBatches, DocumentEmbeddingServiceError } from "../dist/document-embedding-service.js";
import { initializeKnowledgeBase } from "../dist/knowledge-base.js";
import {
  assertLiveApiKeyConfigured,
  classifyLiveError,
  createGuardedDocumentProvider,
  createGuardedQueryProvider,
  createLiveFailureDiagnostic,
  formatLiveFailureDiagnostic,
  LiveConfigurationError,
  LiveGuardRejectionError,
} from "../dist/experiments/knowledge-base-experiment-support.js";
import { APPROVED_LIVE_QUESTIONS } from "../dist/experiments/synthetic-fixture-safety.js";
import { deterministicFourDimensionalVector } from "../dist/experiments/document-embedding-integration.js";

const fixtureDirectory = fileURLToPath(new URL("./fixtures/synthetic-layout-docs/", import.meta.url));

function diagnostic(error, overrides = {}) {
  return createLiveFailureDiagnostic({
    stage: "knowledge-base-initialization",
    error,
    startedAt: 100,
    now: 175,
    completedStages: ["argument-validation", "fixture-preflight"],
    ...overrides,
  });
}

test("live command loads .env using a temporary synthetic value only", async () => {
  const dir = await mkdtemp(path.join(os.tmpdir(), "phase-5c3-env-"));
  const envPath = path.join(dir, "synthetic.env");
  const name = `PHASE_5C3_SYNTHETIC_${Date.now()}_${Math.random().toString(36).slice(2)}`;
  const previous = process.env[name];
  try {
    await writeFile(envPath, `${name}=synthetic-only-value\n`, "utf8");
    const script = (await readFile(new URL("../package.json", import.meta.url), "utf8"));
    assert.match(script, /experiment:knowledge-base:live[^\n]*--env-file-if-exists=\.env/);
    process.loadEnvFile(envPath);
    assert.equal(process.env[name], "synthetic-only-value");
  } finally {
    if (previous === undefined) delete process.env[name];
    else process.env[name] = previous;
    await rm(dir, { recursive: true, force: true });
  }
});

test("missing or empty live API key is a safe configuration error", () => {
  for (const value of [undefined, "", "   "]) {
    assert.throws(() => assertLiveApiKeyConfigured(value), (error) => error instanceof LiveConfigurationError);
    assert.equal(classifyLiveError(new LiveConfigurationError()).category, "configuration-error");
  }
  assert.doesNotThrow(() => assertLiveApiKeyConfigured("synthetic-key-value"));
});

test("HTTP statuses map to safe categories and retain only valid numeric status", () => {
  const expected = new Map([
    [400, "invalid-request"],
    [401, "authentication"],
    [403, "permission"],
    [429, "rate-limit-or-quota"],
    [500, "provider-unavailable"],
    [503, "provider-unavailable"],
  ]);
  for (const [status, category] of expected) {
    const error = Object.assign(new Error("SYNTHETIC_SECRET_NEVER_LOG"), { status });
    assert.deepEqual(classifyLiveError(error), { category, httpStatus: status });
    const output = formatLiveFailureDiagnostic(diagnostic(error));
    assert.ok(!output.includes("SYNTHETIC_SECRET_NEVER_LOG"));
  }
});

test("structured network codes are classified without reading error messages", () => {
  const error = Object.assign(new Error("SYNTHETIC_SECRET_NEVER_LOG"), { code: "ECONNRESET" });
  assert.deepEqual(classifyLiveError(error), { category: "network-failure", httpStatus: null });
  assert.equal(classifyLiveError(Object.assign(new Error(), { code: "NOT_A_NETWORK_CODE" })).category, "unknown");
});

test("unknown errors and malformed status properties stay unknown and are omitted safely", () => {
  const malformed = ["401", 99, 600, NaN, Infinity, null, { code: "401" }];
  for (const status of malformed) {
    const result = classifyLiveError(Object.assign(new Error("SYNTHETIC_SECRET_NEVER_LOG"), { status }));
    assert.equal(result.category, "unknown");
    assert.equal(result.httpStatus, null);
  }
  const getterError = new Error("safe");
  Object.defineProperty(getterError, "status", { get() { throw new Error("SYNTHETIC_SECRET_NEVER_LOG"); } });
  assert.deepEqual(classifyLiveError(getterError), { category: "unknown", httpStatus: null });
  assert.ok(!formatLiveFailureDiagnostic(diagnostic(getterError)).includes("SYNTHETIC_SECRET_NEVER_LOG"));
});

test("diagnostic formatter allowlists fields and normalizes malformed diagnostic values", () => {
  const base = diagnostic(new Error("SYNTHETIC_SECRET_NEVER_LOG"));
  const output = formatLiveFailureDiagnostic(Object.assign(base, {
    credential: "SYNTHETIC_SECRET_NEVER_LOG",
    category: "SYNTHETIC_SECRET_NEVER_LOG",
    httpStatus: "401",
    completedStages: [...base.completedStages, "SYNTHETIC_SECRET_NEVER_LOG"],
    documentProvider: { attemptedCalls: "SYNTHETIC_SECRET_NEVER_LOG", forwardedCalls: 0, fulfilledCalls: 0 },
  }));
  const parsed = JSON.parse(output);
  assert.equal(parsed.category, "unknown");
  assert.equal(parsed.httpStatus, null);
  assert.deepEqual(parsed.completedStages, ["argument-validation", "fixture-preflight"]);
  assert.equal(parsed.documentProvider.attemptedCalls, null);
  assert.ok(!output.includes("SYNTHETIC_SECRET_NEVER_LOG"));
  assert.equal(Object.hasOwn(parsed, "credential"), false);
});

test("document service retains only safe HTTP status on a directly thrown provider error", async () => {
  const docs = [new Document({ pageContent: "synthetic document" })];
  const providerError = Object.assign(new Error("SYNTHETIC_SECRET_NEVER_LOG"), { status: 401 });
  await assert.rejects(
    embedDocumentsInBatches(docs, { async embedDocuments() { throw providerError; } }, { expectedDimensions: 2 }),
    (error) => {
      assert.ok(error instanceof DocumentEmbeddingServiceError);
      assert.equal(error.category, "provider-failure");
      assert.equal(error.completedDocuments, 0);
      assert.equal(error.batchNumber, 1);
      assert.equal(error.httpStatus, 401);
      assert.ok(!error.message.includes("SYNTHETIC_SECRET_NEVER_LOG"));
      return true;
    },
  );
});

test("document guard rejection is distinguishable before forwarding", async () => {
  const provider = createGuardedDocumentProvider(["approved chunk"], [1], { async embedDocuments() { assert.fail("must not forward"); } });
  await assert.rejects(provider.embedDocuments(["changed chunk"]), LiveGuardRejectionError);
  const result = diagnostic(new LiveGuardRejectionError(), { documentProvider: provider, guardRejected: provider.lastGuardRejected });
  assert.equal(result.category, "guard-rejection");
  assert.deepEqual(result.documentProvider, { attemptedCalls: 1, forwardedCalls: 0, fulfilledCalls: 0 });
});

test("fixture recheck rejection is sanitized and counted before provider forwarding", async () => {
  const provider = createGuardedDocumentProvider(
    ["approved chunk"],
    [1],
    { async embedDocuments() { assert.fail("must not forward"); } },
    async () => { throw new Error("SYNTHETIC_SECRET_NEVER_LOG"); },
  );
  const document = new Document({ pageContent: "approved chunk" });
  await assert.rejects(embedDocumentsInBatches([document], provider, { expectedDimensions: 2 }), (error) => {
    const result = diagnostic(error, { stage: "document-embedding", documentProvider: provider, guardRejected: provider.lastGuardRejected });
    assert.equal(result.category, "guard-rejection");
    assert.equal(result.failedBatchNumber, 1);
    assert.deepEqual(result.documentProvider, { attemptedCalls: 1, forwardedCalls: 0, fulfilledCalls: 0 });
    assert.ok(!formatLiveFailureDiagnostic(result).includes("SYNTHETIC_SECRET_NEVER_LOG"));
    return true;
  });
});

test("empty vectors from a provider become invalid response without inferred HTTP status", async () => {
  const docs = [new Document({ pageContent: "synthetic document" })];
  const guard = createGuardedDocumentProvider(
    ["synthetic document"],
    [1],
    { async embedDocuments() { return [[]]; } },
  );
  await assert.rejects(
    embedDocumentsInBatches(docs, guard, { expectedDimensions: 2 }),
    (error) => {
      assert.equal(error.category, "invalid-provider-response");
      const result = diagnostic(error, { stage: "document-embedding", documentProvider: guard });
      assert.equal(result.category, "invalid-provider-response");
      assert.equal(result.httpStatus, null);
      assert.equal(result.validatedEmbeddingCount, 0);
      assert.deepEqual(result.documentProvider, { attemptedCalls: 1, forwardedCalls: 1, fulfilledCalls: 1 });
      return true;
    },
  );
});

test("failure after one validated batch reports exact counters and one-based batch index", async () => {
  let calls = 0;
  const underlying = {
    async embedDocuments(texts) {
      calls += 1;
      if (calls === 2) throw Object.assign(new Error("SYNTHETIC_SECRET_NEVER_LOG"), { status: 429 });
      return texts.map(() => [1, 2]);
    },
  };
  const guard = createGuardedDocumentProvider(["one", "two"], [1, 1], underlying);
  const documents = ["one", "two"].map((pageContent) => new Document({ pageContent }));
  await assert.rejects(embedDocumentsInBatches(documents, guard, { expectedDimensions: 2, batchSize: 1 }), (error) => {
    const result = diagnostic(error, { stage: "document-embedding", documentProvider: guard });
    assert.equal(result.category, "rate-limit-or-quota");
    assert.equal(result.httpStatus, 429);
    assert.equal(result.failedBatchNumber, 2);
    assert.equal(result.validatedEmbeddingCount, 1);
    assert.deepEqual(result.documentProvider, { attemptedCalls: 2, forwardedCalls: 2, fulfilledCalls: 1 });
    assert.ok(!formatLiveFailureDiagnostic(result).includes("SYNTHETIC_SECRET_NEVER_LOG"));
    return true;
  });
});

test("query failure after successful initialization reports one-based query index and query counters", async () => {
  const documents = {
    async embedDocuments(texts) { return texts.map(deterministicFourDimensionalVector); },
  };
  const queryGuard = createGuardedQueryProvider(
    [APPROVED_LIVE_QUESTIONS[0].text],
    { async embedQuery() { throw Object.assign(new Error("SYNTHETIC_SECRET_NEVER_LOG"), { status: 503 }); } },
  );
  const kb = await initializeKnowledgeBase(fixtureDirectory, {
    documentEmbeddingProvider: documents,
    queryEmbeddingProvider: queryGuard,
    expectedDimensions: 4,
    batchSize: 5,
  });
  await assert.rejects(kb.store.similaritySearchWithScore(APPROVED_LIVE_QUESTIONS[0].text, 3), (error) => {
    const result = diagnostic(error, {
      stage: "query-search",
      completedStages: ["argument-validation", "fixture-preflight", "provider-initialization", "knowledge-base-initialization"],
      queryProvider: queryGuard,
      validatedEmbeddingCount: kb.stats.embeddedDocumentCount,
      failedQueryIndex: 1,
    });
    assert.equal(result.category, "provider-unavailable");
    assert.equal(result.httpStatus, 503);
    assert.equal(result.failedQueryIndex, 1);
    assert.equal(result.validatedEmbeddingCount, 12);
    assert.deepEqual(result.queryProvider, { attemptedCalls: 1, forwardedCalls: 1, fulfilledCalls: 0 });
    assert.deepEqual(result.completedStages, ["argument-validation", "fixture-preflight", "provider-initialization", "knowledge-base-initialization"]);
    assert.equal(result.elapsedMs, 75);
    assert.ok(!formatLiveFailureDiagnostic(result).includes("SYNTHETIC_SECRET_NEVER_LOG"));
    return true;
  });
});

test("diagnostic counts distinguish known zero from unavailable validated embedding count", () => {
  const result = diagnostic(new Error("SYNTHETIC_SECRET_NEVER_LOG"));
  assert.equal(result.documentProvider.attemptedCalls, 0);
  assert.equal(result.queryProvider.attemptedCalls, 0);
  assert.equal(result.validatedEmbeddingCount, 0);
  const withProvider = diagnostic(new Error("SYNTHETIC_SECRET_NEVER_LOG"), {
    documentProvider: createGuardedDocumentProvider([], [], { async embedDocuments() { return []; } }),
  });
  assert.equal(withProvider.validatedEmbeddingCount, 0);
  const unavailable = diagnostic(new Error("SYNTHETIC_SECRET_NEVER_LOG"), {
    documentProvider: Object.assign(createGuardedDocumentProvider([], [], { async embedDocuments() { return []; } }), { invocations: 1 }),
  });
  assert.equal(unavailable.validatedEmbeddingCount, null);
});
