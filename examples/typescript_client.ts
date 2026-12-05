// Calling Routy with the official OpenAI TypeScript SDK.
//
//   npm install openai
//   ROUTY_API_KEY=... npx tsx examples/typescript_client.ts [model]
//
// Only baseURL and apiKey change compared with calling OpenAI directly.
import OpenAI from "openai";

const baseURL = `${process.env.ROUTY_URL ?? "http://localhost:8000"}/v1`;
const model = process.argv[2] ?? "nvidia/nemotron-3.5-lightning";
const client = new OpenAI({ apiKey: process.env.ROUTY_API_KEY, baseURL });

async function main() {
  // 1. Models this gateway can serve right now.
  const models = await client.models.list();
  console.log("available:", models.data.map((m) => m.id));

  // 2. A normal completion, with Routy's response headers.
  const { data: response, response: raw } = await client.chat.completions
    .create({
      model,
      messages: [{ role: "user", content: "Explain distributed systems in two sentences." }],
      max_tokens: 200,
    })
    .withResponse();
  console.log(`\n[${response.model} via ${raw.headers.get("x-routy-provider")}, fallback=${raw.headers.get("x-routy-fallback")}]`);
  console.log(response.choices[0].message.content);
  console.log("usage:", response.usage ?? "not reported by provider");

  // 3. Streaming.
  console.log("\nstreaming:");
  const stream = await client.chat.completions.create({
    model,
    messages: [{ role: "user", content: "Write a haiku about load balancers." }],
    stream: true,
    stream_options: { include_usage: true },
  });
  for await (const chunk of stream) {
    const delta = chunk.choices[0]?.delta?.content;
    if (delta) process.stdout.write(delta);
    if (chunk.usage) console.log(`\nusage: ${chunk.usage.total_tokens} tokens`);
  }

  // 4. Routy options (fallbacks, deadline, tags) ride along as an extra body field.
  const withOptions = await client.chat.completions.create({
    model,
    messages: [{ role: "user", content: "Say hi." }],
    // @ts-expect-error: Routy extension, not part of the OpenAI types
    routy: { fallback_models: ["groq/gpt-oss-20b"], timeout: 20, tags: { example: "typescript" } },
  });
  console.log("\nanswered by:", withOptions.model);

  // 5. Errors map to the SDK's error classes.
  try {
    await client.chat.completions.create({ model: "does/not-exist", messages: [{ role: "user", content: "hi" }] });
  } catch (e) {
    if (e instanceof OpenAI.NotFoundError) console.log("not found:", e.code);
    else throw e;
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
