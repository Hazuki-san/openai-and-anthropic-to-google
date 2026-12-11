import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import {
  anthropicRequestToGoogle,
  createGoogleToAnthropicStream,
  googleResponseToAnthropic,
} from "../src/messages.js";
import {
  createGoogleToResponsesStream,
  googleResponseToResponses,
  responsesRequestToGoogle,
} from "../src/responses.js";
import {
  chatCompletionsRequestToGoogle,
  createGoogleToChatCompletionsStream,
  googleResponseToChatCompletion,
} from "../src/chat-completions.js";
import {
  createInteractionsToGenerateContentStream,
  generateContentToInteractions,
  interactionResponseToGenerateContent,
  shouldUseInteractions,
} from "../src/interactions.js";
import { KeyPool } from "../src/key-pool.js";
import {
  DUMMY_THOUGHT_SIGNATURE,
  cleanJsonSchema,
  toGoogleToolSchema,
} from "../src/google.js";

test("cleanJsonSchema preserves modern JSON Schema keywords while stripping $schema", () => {
  const schema = cleanJsonSchema(
    {
      $schema: "https://json-schema.org/draft/2020-12/schema",
      additionalProperties: false,
      properties: {
        count: { type: ["integer", "null"], minimum: 1 },
        tags: { type: "array", maxItems: 5, items: { enum: [1, 2] } },
      },
      required: ["count"],
    },
    { requireObjectRoot: true }
  );

  assert.equal(schema.type, "object");
  assert.equal(schema.$schema, undefined);
  assert.equal(schema.additionalProperties, false);
  assert.deepEqual(schema.properties.count.type, ["integer", "null"]);
  assert.equal(schema.properties.tags.maxItems, 5);
});

test("legacy toGoogleToolSchema strips unsupported JSON Schema keywords and stringifies int64/enums", () => {
  const schema = toGoogleToolSchema({
    $schema: "https://json-schema.org/draft/2020-12/schema",
    additionalProperties: false,
    properties: {
      count: { type: ["integer", "null"], minimum: 1 },
      tags: { type: "array", maxItems: 5, items: { enum: [1, 2] } },
    },
    required: ["count"],
  });

  assert.equal(schema.type, "object");
  assert.equal(schema.$schema, undefined);
  assert.equal(schema.additionalProperties, undefined);
  assert.equal(schema.properties.count.type, "integer");
  assert.equal(schema.properties.count.nullable, true);
  assert.equal(schema.properties.tags.maxItems, "5");
  assert.deepEqual(schema.properties.tags.items.enum, ["1", "2"]);
  assert.equal(schema.properties.tags.items.type, "integer");
});

test("anthropicRequestToGoogle uses parametersJsonSchema and handles Gemini 4 thinking", () => {
  const { model, stream, payload } = anthropicRequestToGoogle({
    model: "gemini-4-neon",
    stream: true,
    max_tokens: 4096,
    temperature: 0.7,
    system: [{ type: "text", text: "Be concise." }],
    thinking: { type: "enabled", budget_tokens: 8000 },
    tools: [
      {
        name: "get_weather",
        description: "Get weather",
        input_schema: {
          $schema: "https://json-schema.org/draft/2020-12/schema",
          type: "object",
          properties: { city: { type: "string" } },
          required: ["city"],
          additionalProperties: false,
        },
      },
    ],
    tool_choice: { type: "tool", name: "get_weather" },
    messages: [
      { role: "user", content: "Weather in Tokyo?" },
      {
        role: "assistant",
        content: [
          { type: "thinking", thinking: "Need tool", signature: "sig_abc" },
          {
            type: "tool_use",
            id: "toolu_1",
            name: "get_weather",
            input: { city: "Tokyo" },
          },
        ],
      },
      {
        role: "user",
        content: [
          {
            type: "tool_result",
            tool_use_id: "toolu_1",
            content: "Sunny 22C",
          },
        ],
      },
    ],
  });

  assert.equal(model, "gemini-4-neon");
  assert.equal(stream, true);
  assert.equal(payload.systemInstruction.parts[0].text, "Be concise.");
  assert.equal(payload.generationConfig.temperature, undefined);
  assert.deepEqual(payload.generationConfig.thinkingConfig, {
    includeThoughts: true,
    thinkingLevel: "MEDIUM",
  });
  const fnDecl = payload.tools[0].functionDeclarations[0];
  assert.equal(fnDecl.parameters, undefined);
  assert.equal(fnDecl.parametersJsonSchema.additionalProperties, false);
  assert.equal(fnDecl.parametersJsonSchema.$schema, undefined);
  assert.equal(payload.contents[1].parts[0].thoughtSignature, "sig_abc");
  assert.equal(
    payload.contents[2].parts[0].functionResponse.name,
    "get_weather"
  );
});

test("googleResponseToAnthropic & stream handle thinking, signature, text, and tool_use", () => {
  const googleBody = {
    modelVersion: "gemini-2.5-pro",
    candidates: [
      {
        finishReason: "STOP",
        content: {
          role: "model",
          parts: [
            { text: "Let me check.", thought: true, thoughtSignature: "sig_1" },
            { text: "Checking now." },
            { functionCall: { id: "call_1", name: "lookup", args: { q: "hi" } } },
          ],
        },
      },
    ],
    usageMetadata: {
      promptTokenCount: 100,
      cachedContentTokenCount: 20,
      candidatesTokenCount: 30,
      thoughtsTokenCount: 10,
    },
  };

  const blocking = googleResponseToAnthropic(googleBody, "gemini-2.5-pro");
  assert.equal(blocking.stop_reason, "tool_use");
  assert.equal(blocking.usage.input_tokens, 80);
  assert.equal(blocking.usage.cache_read_input_tokens, 20);
  assert.equal(blocking.usage.output_tokens, 40);
  assert.equal(blocking.content[0].signature, "sig_1");

  const stream = createGoogleToAnthropicStream("gemini-2.5-pro");
  const events = [...stream.push(googleBody), ...stream.end()];
  assert.equal(events[0].type, "message_start");
  assert.equal(events[events.length - 1].type, "message_stop");
  const deltaEv = events.find((e) => e.type === "message_delta");
  assert.equal(deltaEv.delta.stop_reason, "tool_use");
});

test("responsesRequestToGoogle uses parametersJsonSchema, responseJsonSchema, and reasoning signatures", () => {
  const { payload } = responsesRequestToGoogle({
    model: "gemini-4-neon",
    instructions: "System prompt",
    reasoning: { effort: "xhigh" },
    text: {
      format: {
        type: "json_schema",
        name: "out",
        schema: {
          type: "object",
          properties: { ok: { type: "boolean" } },
          additionalProperties: false,
        },
      },
    },
    tools: [
      {
        type: "function",
        name: "search",
        parameters: { type: "object", properties: { q: { type: "string" } } },
      },
      { type: "web_search" },
    ],
    input: [
      { role: "user", content: [{ type: "input_text", text: "Find info" }] },
      { type: "reasoning", encrypted_content: "sig_resp_1", summary: [] },
      {
        type: "function_call",
        call_id: "call_42",
        name: "search",
        arguments: '{"q":"gemini"}',
      },
      {
        type: "function_call_output",
        call_id: "call_42",
        output: "Found 3 docs",
      },
    ],
  });

  assert.equal(payload.generationConfig.thinkingConfig.thinkingLevel, "XHIGH");
  assert.equal(payload.generationConfig.responseMimeType, "application/json");
  assert.equal(
    payload.generationConfig.responseJsonSchema.additionalProperties,
    false
  );
  assert.equal(payload.tools[0].functionDeclarations[0].name, "search");
  assert.ok(payload.tools[0].functionDeclarations[0].parametersJsonSchema);
  assert.deepEqual(payload.tools[1], { googleSearch: {} });
  assert.equal(payload.contents[1].parts[0].thoughtSignature, "sig_resp_1");
});

test("responsesRequestToGoogle injects dummy thoughtSignature when function_call has none", () => {
  const { payload } = responsesRequestToGoogle({
    model: "gemini-2.5-pro",
    input: [
      { role: "user", content: "Hi" },
      { type: "function_call", call_id: "c1", name: "ping", arguments: "{}" },
    ],
  });
  assert.equal(
    payload.contents[1].parts[0].thoughtSignature,
    DUMMY_THOUGHT_SIGNATURE
  );
});

test("chatCompletionsRequestToGoogle & response converters work for blocking and streaming", () => {
  const { payload } = chatCompletionsRequestToGoogle({
    model: "gemini-4-neon",
    reasoning_effort: "high",
    messages: [
      { role: "system", content: "Be helpful" },
      { role: "user", content: "Hi" },
    ],
    tools: [
      {
        type: "function",
        function: {
          name: "ping",
          parameters: { type: "object", properties: {} },
        },
      },
    ],
  });
  assert.equal(payload.systemInstruction.parts[0].text, "Be helpful");
  assert.equal(payload.generationConfig.thinkingConfig.thinkingLevel, "HIGH");
  assert.ok(payload.tools[0].functionDeclarations[0].parametersJsonSchema);

  const googleRes = {
    modelVersion: "gemini-4-neon",
    candidates: [
      {
        finishReason: "STOP",
        content: {
          role: "model",
          parts: [
            { text: "plan", thought: true, thoughtSignature: "sig_chat" },
            { text: "Hello!" },
          ],
        },
      },
    ],
    usageMetadata: {
      promptTokenCount: 20,
      candidatesTokenCount: 5,
      thoughtsTokenCount: 4,
    },
  };

  const blocking = googleResponseToChatCompletion(googleRes, "gemini-4-neon");
  assert.equal(blocking.object, "chat.completion");
  assert.equal(blocking.choices[0].message.content, "Hello!");
  assert.equal(blocking.choices[0].message.reasoning_content, "plan");
  assert.equal(blocking.choices[0].message.reasoning_signature, "sig_chat");
  assert.equal(blocking.usage.completion_tokens, 9);

  const stream = createGoogleToChatCompletionsStream("gemini-4-neon");
  const chunks = [...stream.push(googleRes), ...stream.end()];
  assert.equal(chunks[0].choices[0].delta.reasoning_content, "plan");
  assert.equal(chunks[1].choices[0].delta.content, "Hello!");
  assert.equal(chunks[2].choices[0].finish_reason, "stop");
  assert.equal(chunks[3].usage.completion_tokens, 9);
});

test("Interactions API request/response and streaming adapters", () => {
  assert.equal(shouldUseInteractions("deep-research-pro-preview"), true);
  assert.equal(shouldUseInteractions("genie-2"), true);
  assert.equal(shouldUseInteractions("gemini-2.5-pro"), false);

  const req = anthropicRequestToGoogle({
    model: "gemini-4-neon",
    stream: true,
    max_tokens: 1024,
    system: "Sys",
    thinking: { type: "enabled", budget_tokens: 4000 },
    messages: [{ role: "user", content: "Hello" }],
  });
  const intPayload = generateContentToInteractions(req);
  assert.equal(intPayload.model, "gemini-4-neon");
  assert.equal(intPayload.system_instruction, "Sys");
  assert.equal(intPayload.generation_config.thinking_level, "medium");
  assert.equal(intPayload.generation_config.thinking_summaries, "auto");
  assert.equal(intPayload.input[0].type, "user_input");

  const agentPayload = generateContentToInteractions({
    model: "deep-research-pro",
    stream: true,
    payload: {
      contents: [{ role: "user", parts: [{ text: "Research X" }] }],
      generationConfig: { thinkingConfig: { includeThoughts: true } },
    },
  });
  assert.equal(agentPayload.agent, "deep-research-pro");
  assert.equal(agentPayload.model, undefined);
  assert.equal(agentPayload.background, true);
  assert.deepEqual(agentPayload.agent_config, {
    type: "deep-research",
    thinking_summaries: "auto",
  });

  const gcBody = interactionResponseToGenerateContent(
    {
      model: "gemini-4-neon",
      status: "completed",
      steps: [
        {
          type: "thought",
          signature: "sig_i1",
          summary: [{ type: "text", text: "hmm" }],
        },
        {
          type: "model_output",
          content: [{ type: "text", text: "Answer" }],
        },
      ],
      usage: {
        total_input_tokens: 15,
        total_output_tokens: 5,
        total_thought_tokens: 3,
      },
    },
    "gemini-4-neon"
  );
  const respObj = googleResponseToResponses(gcBody, "gemini-4-neon");
  assert.equal(respObj.output_text, "Answer");
  assert.equal(respObj.output[0].encrypted_content, "sig_i1");
  assert.equal(respObj.usage.output_tokens, 8);

  const adapter = createInteractionsToGenerateContentStream("gemini-4-neon");
  const respStream = createGoogleToResponsesStream("gemini-4-neon");
  const sseEvents = [
    { event_type: "interaction.created", interaction: { id: "int_1", model: "gemini-4-neon" } },
    { event_type: "step.start", index: 0, step: { type: "function_call", id: "c1", name: "do_it" } },
    { event_type: "step.delta", index: 0, delta: { type: "arguments_delta", arguments: '{"x":' } },
    { event_type: "step.delta", index: 0, delta: { type: "arguments_delta", arguments: "1}" } },
    { event_type: "step.stop", index: 0 },
    {
      event_type: "interaction.completed",
      interaction: { status: "requires_action", usage: { total_input_tokens: 10, total_output_tokens: 4 } },
    },
  ];
  const outEvents = [];
  for (const ev of sseEvents) {
    for (const chunk of adapter.push(ev)) {
      outEvents.push(...respStream.push(chunk));
    }
  }
  for (const chunk of adapter.end()) {
    outEvents.push(...respStream.push(chunk));
  }
  outEvents.push(...respStream.end());

  const completed = outEvents.find((e) => e.type === "response.completed");
  assert.ok(completed);
  assert.equal(completed.response.output[0].type, "function_call");
  assert.equal(completed.response.output[0].name, "do_it");
  assert.equal(completed.response.output[0].arguments, '{"x":1}');
});

test("KeyPool rotates keys and skips rate-limited keys on 429", async () => {
  const pool = new KeyPool(["key-a", "key-b"]);
  const seen = [];
  const res = await pool.withKey("", async (k) => {
    seen.push(k);
    if (k === "key-a") return { status: 429, ok: false };
    return { status: 200, ok: true, key: k };
  });
  assert.deepEqual(seen, ["key-a", "key-b"]);
  assert.equal(res.status, 200);
  assert.equal(res.key, "key-b");
  assert.equal(pool.acquire(), "key-b");
});

test("HTTP server end-to-end /v1/messages, /v1/responses, /v1/chat/completions, and Interactions", async () => {
  const seenKeys = [];
  const mockGoogle = http.createServer((req, res) => {
    const key = req.headers["x-goog-api-key"];
    seenKeys.push(key);
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      if (key === "key-1") {
        res.writeHead(429, { "content-type": "application/json" });
        return res.end(JSON.stringify({ error: { message: "Rate limited" } }));
      }
      if (req.url.includes("/interactions")) {
        res.writeHead(200, { "content-type": "application/json" });
        return res.end(
          JSON.stringify({
            id: "int_abc",
            model: "genie-2",
            status: "completed",
            steps: [
              { type: "model_output", content: [{ type: "text", text: "Interactions OK" }] },
            ],
            usage: { total_input_tokens: 5, total_output_tokens: 3 },
          })
        );
      }
      if (req.url.includes("streamGenerateContent")) {
        res.writeHead(200, { "content-type": "text/event-stream" });
        const chunk = {
          modelVersion: "gemini-4-neon",
          candidates: [
            {
              finishReason: "STOP",
              content: { role: "model", parts: [{ text: "Streamed OK" }] },
            },
          ],
          usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 5 },
        };
        res.write(`data: ${JSON.stringify(chunk)}\n\n`);
        res.end();
      } else {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            modelVersion: "gemini-4-neon",
            candidates: [
              {
                finishReason: "STOP",
                content: { role: "model", parts: [{ text: "Blocking OK" }] },
              },
            ],
            usageMetadata: { promptTokenCount: 10, candidatesTokenCount: 5 },
          })
        );
      }
    });
  });

  await new Promise((resolve) => mockGoogle.listen(0, "127.0.0.1", resolve));
  const mockPort = mockGoogle.address().port;

  const { config } = await import("../src/config.js");
  const { keyPool } = await import("../src/key-pool.js");
  const prevBase = config.googleApiBase;
  const prevKeys = keyPool.entries.map((e) => e.key);
  config.googleApiBase = `http://127.0.0.1:${mockPort}`;
  keyPool.setKeys(["key-1", "key-2"]);

  const { createServer } = await import("../src/server.js");
  const proxyServer = createServer();
  await new Promise((resolve) => proxyServer.listen(0, "127.0.0.1", resolve));
  const proxyPort = proxyServer.address().port;

  try {
    // 1. Blocking /v1/messages (hits key-1 429, rotates to key-2)
    const r1 = await fetch(`http://127.0.0.1:${proxyPort}/v1/messages`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "gemini-4-neon",
        max_tokens: 100,
        messages: [{ role: "user", content: "Hi" }],
      }),
    });
    assert.equal(r1.status, 200);
    const j1 = await r1.json();
    assert.equal(j1.content[0].text, "Blocking OK");
    assert.deepEqual(seenKeys.slice(0, 2), ["key-1", "key-2"]);

    // 2. Streaming /v1/responses
    const r2 = await fetch(`http://127.0.0.1:${proxyPort}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "gemini-4-neon",
        stream: true,
        input: "Hi",
      }),
    });
    assert.equal(r2.status, 200);
    const sseText = await r2.text();
    assert.ok(sseText.includes("event: response.created"));
    assert.ok(sseText.includes("Streamed OK"));
    assert.ok(sseText.includes("event: response.completed"));

    // 3. Streaming /v1/chat/completions
    const r3 = await fetch(
      `http://127.0.0.1:${proxyPort}/v1/chat/completions`,
      {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          model: "gemini-4-neon",
          stream: true,
          messages: [{ role: "user", content: "Hi" }],
        }),
      }
    );
    assert.equal(r3.status, 200);
    const chatSse = await r3.text();
    assert.ok(chatSse.includes("Streamed OK"));
    assert.ok(chatSse.includes("data: [DONE]"));

    // 4. Auto-routed Interactions model via /v1/responses
    const r4 = await fetch(`http://127.0.0.1:${proxyPort}/v1/responses`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "genie-2",
        input: "Hi",
      }),
    });
    assert.equal(r4.status, 200);
    const j4 = await r4.json();
    assert.equal(j4.output_text, "Interactions OK");
  } finally {
    config.googleApiBase = prevBase;
    keyPool.setKeys(prevKeys);
    proxyServer.close();
    mockGoogle.close();
  }
});
