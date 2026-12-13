import { z } from "zod";

/** The small JSON response contract requested from Gemini. */
export const structuredAnswerSchema = z.object({
  status: z.enum(["answered", "not_found"]),
  answer: z.string(),
  citations: z.array(z.string()),
}).strict();

export type StructuredAnswer = z.infer<typeof structuredAnswerSchema>;
