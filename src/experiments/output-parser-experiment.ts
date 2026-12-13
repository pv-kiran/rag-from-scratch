import assert from "node:assert/strict";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { AIMessage, AIMessageChunk } from "@langchain/core/messages";
import { BaseOutputParser, StringOutputParser } from "@langchain/core/output_parsers";
import { Runnable, RunnableLambda } from "@langchain/core/runnables";

export async function runOutputParserExperiment() {
  const parser = new StringOutputParser();
  const plain = new AIMessage("CSS Grid creates two-dimensional layouts.");
  const empty = new AIMessage("");
  const whitespace = new AIMessage("  preserve these spaces  ");
  const multiline = new AIMessage("first line\nsecond line");
  const blocks = new AIMessage({ content: [
    { type: "text", text: "first" },
    { type: "text", text: "second" },
  ] });
  const toolCall = new AIMessage({
    content: "The visible text is retained.",
    tool_calls: [{ id: "synthetic-tool-call", name: "example_tool", args: { value: "hidden from parsed text" }, type: "tool_call" }],
  });
  const reasoning = new AIMessage({ content: [{ type: "reasoning", reasoning: "Synthetic reasoning content." }] });
  const image = new AIMessage({ content: [{ type: "image_url", image_url: { url: "data:image/png;base64,AA==" } }] });

  const imageResult = await parser.invoke(image).then(
    (value) => ({ fulfilled: true, value }),
    (error: unknown) => ({ fulfilled: false, errorName: error instanceof Error ? error.name : "unknown" }),
  );
  const outputs = {
    plain: await parser.invoke(plain),
    empty: await parser.invoke(empty),
    whitespace: await parser.invoke(whitespace),
    multiline: await parser.invoke(multiline),
    blocks: await parser.invoke(blocks),
    toolCall: await parser.invoke(toolCall),
    reasoning: await parser.invoke(reasoning),
    imageTextAccessor: image.text,
    imageParser: imageResult,
    directPlain: plain.content,
    directPlainText: plain.text,
    parsePlainText: await parser.parse(plain.text),
  };
  assert.equal(outputs.plain, "CSS Grid creates two-dimensional layouts.");
  assert.equal(outputs.empty, "");
  assert.equal(outputs.whitespace, "  preserve these spaces  ");
  assert.equal(outputs.multiline, "first line\nsecond line");
  assert.equal(outputs.blocks, "firstsecond");
  assert.equal(outputs.toolCall, "The visible text is retained.");
  assert.equal(outputs.reasoning, "");
  assert.equal(outputs.imageTextAccessor, "");
  assert.deepEqual(outputs.imageParser, { fulfilled: false, errorName: "Error" });

  const composed = await RunnableLambda.from((message: AIMessage) => message)
    .pipe(parser)
    .invoke(plain);
  const batch = await parser.batch([plain, empty, whitespace]);
  const streamedChunks: string[] = [];
  async function* syntheticChunks() {
    yield new AIMessageChunk("one");
    yield new AIMessageChunk(" two");
  }
  for await (const chunk of parser.transform(syntheticChunks(), {})) streamedChunks.push(chunk);

  return {
    exportName: "StringOutputParser",
    internalName: StringOutputParser.lc_name(),
    inheritance: {
      baseOutputParser: parser instanceof BaseOutputParser,
      runnable: parser instanceof Runnable,
    },
    outputs,
    runnable: { composed, batch, syntheticChunkTransform: streamedChunks },
    invocationAccounting: {
      messageInvokeAttempts: 8,
      stringParseAttempts: 1,
      composedRunnableInputs: 1,
      batchInputs: batch.length,
      transformedChunks: streamedChunks.length,
      totalParseOperations: 8 + 1 + 1 + batch.length + streamedChunks.length,
      fulfilled: 14,
      rejected: 1,
    },
    note: "Synthetic local messages only; parsing does not assess correctness, grounding, citations, answerability, or schemas.",
  };
}

async function main(): Promise<void> {
  const result = await runOutputParserExperiment();
  console.log("Offline StringOutputParser experiment (synthetic messages; no provider calls)");
  console.log(JSON.stringify(result, null, 2));
}

const invokedPath = process.argv[1] ? path.resolve(process.argv[1]) : "";
if (invokedPath === fileURLToPath(import.meta.url)) {
  main().catch(() => {
    console.error("Output parser experiment failed; message payloads were omitted.");
    process.exitCode = 1;
  });
}
