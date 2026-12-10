import assert from "node:assert/strict";
import test from "node:test";
import { HumanMessage } from "@langchain/core/messages";
import { PromptTemplate } from "@langchain/core/prompts";
import { BasePromptValue, StringPromptValue } from "@langchain/core/prompt_values";
import { RunnableLambda } from "@langchain/core/runnables";
import { runPromptTemplateExperiment } from "../dist/experiments/prompt-template-experiment.js";

test("PromptTemplate discovers variables and formats with fromTemplate and explicit construction", async () => {
  const prompt = PromptTemplate.fromTemplate("Explain {topic} to a {experience} developer.");
  assert.deepEqual(prompt.inputVariables, ["topic", "experience"]);
  assert.equal(await prompt.format({ topic: "React hooks", experience: "beginner" }), "Explain React hooks to a beginner developer.");

  const explicit = new PromptTemplate({
    template: "Explain {topic} to a {experience} developer.",
    inputVariables: ["topic", "experience"],
  });
  assert.equal(await explicit.format({ topic: "React hooks", experience: "beginner" }), "Explain React hooks to a beginner developer.");
});

test("PromptTemplate invoke returns StringPromptValue convertible to a HumanMessage", async () => {
  const prompt = PromptTemplate.fromTemplate("Explain {topic} to a {experience} developer.");
  const value = await prompt.invoke({ topic: "React hooks", experience: "beginner" });
  assert.ok(value instanceof StringPromptValue);
  assert.ok(value instanceof BasePromptValue);
  assert.equal(value.toString(), "Explain React hooks to a beginner developer.");
  const messages = value.toChatMessages();
  assert.equal(messages.length, 1);
  assert.ok(messages[0] instanceof HumanMessage);
  assert.equal(messages[0].text, value.toString());
});

test("PromptTemplate can be reused and repeated placeholders are discovered once", async () => {
  const prompt = PromptTemplate.fromTemplate("{topic} then {topic}");
  assert.deepEqual(prompt.inputVariables, ["topic"]);
  assert.equal(await prompt.format({ topic: "React" }), "React then React");
  assert.equal(await prompt.format({ topic: "CSS Grid" }), "CSS Grid then CSS Grid");
});

test("f-string braces escape literals and inserted brace values are not recursively interpolated", async () => {
  const escaped = PromptTemplate.fromTemplate("Literal braces: {{example}}");
  assert.deepEqual(escaped.inputVariables, []);
  assert.equal(await escaped.format({}), "Literal braces: {example}");

  const prompt = PromptTemplate.fromTemplate("{topic} then {topic}");
  assert.equal(await prompt.format({ topic: "{literal}" }), "{literal} then {literal}");
  assert.throws(() => PromptTemplate.fromTemplate("Unmatched {brace"));
  assert.throws(() => PromptTemplate.fromTemplate("Unmatched brace}"));
});

test("installed PromptTemplate behavior for missing, extra, empty, and non-string values", async () => {
  const prompt = PromptTemplate.fromTemplate("Explain {topic} to a {experience} developer.");
  await assert.rejects(prompt.format({ topic: "React hooks" }));
  assert.equal(
    await prompt.format({ topic: "React hooks", experience: "beginner", ignored: "extra" }),
    "Explain React hooks to a beginner developer.",
  );
  assert.equal(await prompt.format({ topic: "", experience: "beginner" }), "Explain  to a beginner developer.");
  assert.equal(await prompt.format({ topic: 42, experience: "beginner" }), "Explain 42 to a beginner developer.");
});

test("partial variables return new prompts, preserve the original, and allow repeated formatting", async () => {
  const original = PromptTemplate.fromTemplate("You are a {role}. Explain {topic}.");
  const partial = await original.partial({ role: "Tailwind CSS expert" });
  assert.notEqual(partial, original);
  assert.deepEqual(original.inputVariables, ["role", "topic"]);
  assert.equal(original.partialVariables, undefined);
  assert.deepEqual(partial.inputVariables, ["topic"]);
  assert.equal(await partial.format({ topic: "Responsive grid" }), "You are a Tailwind CSS expert. Explain Responsive grid.");
  assert.equal(await partial.format({ topic: "Grid gaps" }), "You are a Tailwind CSS expert. Explain Grid gaps.");

  const completed = await partial.partial({ topic: "Responsive grid" });
  assert.deepEqual(completed.inputVariables, []);
  assert.equal(await completed.format({}), "You are a Tailwind CSS expert. Explain Responsive grid.");
  await assert.rejects(partial.format({}));
});

test("caller values override partials and deterministic function partials run per formatting call", async () => {
  const partial = await PromptTemplate.fromTemplate("You are a {role}. Explain {topic}.")
    .partial({ role: "Tailwind CSS expert" });
  assert.equal(await partial.format({ role: "CSS expert", topic: "Responsive grid" }), "You are a CSS expert. Explain Responsive grid.");

  let evaluations = 0;
  const functionPartial = await PromptTemplate.fromTemplate("{role}: {topic}").partial({
    role: () => {
      evaluations += 1;
      return "Fixed synthetic role";
    },
  });
  assert.equal(await functionPartial.format({ topic: "one" }), "Fixed synthetic role: one");
  assert.equal(await functionPartial.format({ topic: "two" }), "Fixed synthetic role: two");
  assert.equal(evaluations, 2);
});

test("prompt templates support local invoke, batch, and simple pipe formatting", async () => {
  const prompt = PromptTemplate.fromTemplate("Explain {topic}.");
  const invoked = await prompt.invoke({ topic: "Runnable prompt" });
  assert.ok(invoked instanceof StringPromptValue);
  const batch = await prompt.batch([{ topic: "First" }, { topic: "Second" }]);
  assert.deepEqual(batch.map((value) => value.toString()), ["Explain First.", "Explain Second."]);
  const piped = await prompt
    .pipe(RunnableLambda.from((value) => value.toString().toUpperCase()))
    .invoke({ topic: "local pipe" });
  assert.equal(piped, "EXPLAIN LOCAL PIPE.");
});

test("experiment report captures installed prompt observations without model inference", async () => {
  const result = await runPromptTemplateExperiment();
  assert.equal(result.promptTemplate.formatted, "Explain React hooks to a beginner developer.");
  assert.equal(result.promptTemplate.insertedBracesNotReparsed, "{literal} then {literal}");
  assert.equal(result.chatPrompt.promptValueClass, "ChatPromptValue");
  assert.deepEqual(result.messagePlaceholder.requiredTypes, ["system", "human", "ai", "human"]);
  assert.deepEqual(result.runnable.batchValues, ["Explain First.", "Explain Second."]);
  assert.equal(result.runnable.modelInferenceInvocations, 0);
  assert.equal(result.ragFormatting.length, 6);
});
