import crypto from "node:crypto";
import {
  clampThinkingLevel,
  cleanJsonSchema,
  effortToThinkingLevel,
  ensureFunctionCallSignatures,
  isEffortOff,
  mergeConsecutiveRoles,
  normalizeGoogleGenerationConfig,
  normalizeModelName,
  parseDataUrl,
  summarizeGoogleParts,
  usesThinkingLevel,
} from "./google.js";

function shortId() {
  return crypto.randomUUID().replace(/-/g, "").slice(0, 24);
}

function parseJsonArgs(raw) {
  if (raw && typeof raw === "object" && !Array.isArray(raw)) return raw;
  if (typeof raw !== "string" || !raw.trim()) return {};
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? parsed
      : { value: parsed };
  } catch {
    return {};
  }
}

function chatContentToGoogleParts(content) {
  if (typeof content === "string") {
    return content ? [{ text: content }] : [];
  }
  if (!Array.isArray(content)) return [];

  const parts = [];
  for (const part of content) {
    if (!part || typeof part !== "object") continue;
    if (part.type === "text" && typeof part.text === "string" && part.text) {
      parts.push({ text: part.text });
    } else if (part.type === "image_url") {
      const url =
        typeof part.image_url === "string"
          ? part.image_url
          : part.image_url?.url;
      const parsed = parseDataUrl(url);
      if (parsed) {
        parts.push({
          inlineData: { mimeType: parsed.mimeType, data: parsed.data },
        });
      } else if (url) {
        parts.push({ text: `[image attached by URL: ${url}]` });
      }
    } else if (part.type === "file" && part.file?.file_data) {
      const parsed = parseDataUrl(part.file.file_data);
      if (parsed) {
        if (parsed.mimeType.startsWith("text/")) {
          const decoded = Buffer.from(parsed.data, "base64").toString("utf8");
          parts.push({
            text: `[Attached file: ${part.file.filename || "file"}]\n${decoded}`,
          });
        } else {
          parts.push({
            inlineData: { mimeType: parsed.mimeType, data: parsed.data },
          });
        }
      } else {
        parts.push({
          inlineData: {
            mimeType: "application/pdf",
            data: part.file.file_data,
          },
        });
      }
    }
  }
  return parts;
}

function chatEffortToThinkingConfig(effort, model) {
  if (effort == null) return undefined;
  const off = isEffortOff(effort);
  const levelOnly =
    usesThinkingLevel(model) || /gemini-3(?:[.-]|$)/i.test(model ?? "");

  if (levelOnly) {
    const level = off
      ? clampThinkingLevel("MINIMAL", model)
      : effortToThinkingLevel(effort, model) ??
        clampThinkingLevel("HIGH", model);
    return { includeThoughts: !off, thinkingLevel: level };
  }

  if (off) return { includeThoughts: false, thinkingBudget: 0 };
  const budgetMap = {
    minimal: 512,
    low: 2048,
    medium: 8192,
    high: 24576,
    xhigh: 32768,
    max: 32768,
  };
  const budget = budgetMap[String(effort).trim().toLowerCase()] ?? -1;
  return { includeThoughts: true, thinkingBudget: budget };
}

/**
 * Converts an OpenAI `/v1/chat/completions` request body into a Google AI
 * `generateContent` payload.
 */
export function chatCompletionsRequestToGoogle(body) {
  const model = normalizeModelName(body.model);
  const messages = Array.isArray(body.messages) ? body.messages : [];

  let systemText = "";
  const toolNames = new Map();
  for (const msg of messages) {
    if (msg?.role === "assistant" && Array.isArray(msg.tool_calls)) {
      for (const tc of msg.tool_calls) {
        if (tc?.id && tc?.function?.name) {
          toolNames.set(tc.id, tc.function.name);
        }
      }
    }
  }

  const rawContents = [];

  for (const msg of messages) {
    if (!msg || typeof msg !== "object") continue;

    if (msg.role === "system" || msg.role === "developer") {
      const text = chatContentToGoogleParts(msg.content)
        .filter((p) => typeof p.text === "string")
        .map((p) => p.text)
        .join("\n");
      if (text) systemText += (systemText ? "\n" : "") + text;
      continue;
    }

    if (msg.role === "tool") {
      const callId = msg.tool_call_id || "";
      const name = msg.name || toolNames.get(callId) || callId || "function";
      const text =
        typeof msg.content === "string"
          ? msg.content
          : chatContentToGoogleParts(msg.content)
              .filter((p) => typeof p.text === "string")
              .map((p) => p.text)
              .join("\n");
      rawContents.push({
        role: "user",
        parts: [
          {
            functionResponse: {
              name,
              ...(callId ? { id: callId } : {}),
              response: { output: text },
            },
          },
        ],
      });
      continue;
    }

    const googleRole = msg.role === "assistant" ? "model" : "user";
    const parts = chatContentToGoogleParts(msg.content);
    const sig =
      typeof msg.reasoning_signature === "string" && msg.reasoning_signature
        ? msg.reasoning_signature
        : typeof msg.thought_signature === "string" && msg.thought_signature
          ? msg.thought_signature
          : undefined;

    if (googleRole === "model" && Array.isArray(msg.tool_calls)) {
      const fcParts = msg.tool_calls
        .filter((tc) => tc?.function?.name)
        .map((tc, idx) => ({
          functionCall: {
            ...(tc.id ? { id: tc.id } : {}),
            name: tc.function.name,
            args: parseJsonArgs(tc.function.arguments),
          },
          ...(idx === 0 && sig ? { thoughtSignature: sig } : {}),
        }));
      ensureFunctionCallSignatures(fcParts);
      parts.push(...fcParts);
    } else if (googleRole === "model" && sig) {
      if (parts.length > 0) parts[0].thoughtSignature = sig;
      else parts.push({ text: "", thought: true, thoughtSignature: sig });
    }

    if (parts.length > 0) {
      rawContents.push({ role: googleRole, parts });
    }
  }

  const contents = mergeConsecutiveRoles(rawContents);

  const functionDeclarations = [];
  if (Array.isArray(body.tools)) {
    for (const tool of body.tools) {
      if (tool?.type === "function" && tool.function?.name) {
        functionDeclarations.push({
          name: tool.function.name,
          ...(tool.function.description
            ? { description: tool.function.description }
            : {}),
          parametersJsonSchema: cleanJsonSchema(tool.function.parameters, {
            requireObjectRoot: true,
          }),
        });
      }
    }
  }
  const tools = functionDeclarations.length
    ? [{ functionDeclarations }]
    : undefined;

  let toolConfig;
  if (body.tool_choice === "auto") {
    toolConfig = { functionCallingConfig: { mode: "AUTO" } };
  } else if (body.tool_choice === "none") {
    toolConfig = { functionCallingConfig: { mode: "NONE" } };
  } else if (body.tool_choice === "required") {
    toolConfig = { functionCallingConfig: { mode: "ANY" } };
  } else if (
    body.tool_choice?.type === "function" &&
    body.tool_choice?.function?.name
  ) {
    toolConfig = {
      functionCallingConfig: {
        mode: "ANY",
        allowedFunctionNames: [body.tool_choice.function.name],
      },
    };
  }

  const generationConfig = {};
  const maxTokens = body.max_completion_tokens ?? body.max_tokens;
  if (maxTokens != null) generationConfig.maxOutputTokens = maxTokens;
  if (body.temperature != null) generationConfig.temperature = body.temperature;
  if (body.top_p != null) generationConfig.topP = body.top_p;
  if (body.seed != null) generationConfig.seed = body.seed;
  if (typeof body.stop === "string" && body.stop) {
    generationConfig.stopSequences = [body.stop];
  } else if (Array.isArray(body.stop) && body.stop.length > 0) {
    generationConfig.stopSequences = body.stop.slice(0, 5);
  }

  if (body.response_format?.type === "json_object") {
    generationConfig.responseMimeType = "application/json";
  } else if (
    body.response_format?.type === "json_schema" &&
    body.response_format.json_schema?.schema
  ) {
    generationConfig.responseMimeType = "application/json";
    generationConfig.responseJsonSchema = cleanJsonSchema(
      body.response_format.json_schema.schema
    );
  }

  const effort = body.reasoning_effort ?? body.reasoning?.effort;
  const thinkingConfig = chatEffortToThinkingConfig(effort, model);
  if (thinkingConfig) generationConfig.thinkingConfig = thinkingConfig;

  normalizeGoogleGenerationConfig(generationConfig, model);

  const payload = { contents };
  if (systemText) {
    payload.systemInstruction = { parts: [{ text: systemText }] };
  }
  if (tools) payload.tools = tools;
  if (toolConfig) payload.toolConfig = toolConfig;
  if (Object.keys(generationConfig).length > 0) {
    payload.generationConfig = generationConfig;
  }

  return { model, stream: body.stream === true, payload };
}

function googleFinishToOpenAI(finishReason, hasToolCalls) {
  if (!finishReason) return null;
  if (hasToolCalls) return "tool_calls";
  if (finishReason === "MAX_TOKENS" || finishReason === "CONTINUATION") {
    return "length";
  }
  if (
    finishReason === "SAFETY" ||
    finishReason === "RECITATION" ||
    finishReason === "PROHIBITED_CONTENT" ||
    finishReason === "BLOCKLIST" ||
    finishReason === "SPII"
  ) {
    return "content_filter";
  }
  return "stop";
}

function buildChatUsage(usageMetadata) {
  const promptTokens = usageMetadata?.promptTokenCount ?? 0;
  const cachedTokens = usageMetadata?.cachedContentTokenCount ?? 0;
  const reasoningTokens = usageMetadata?.thoughtsTokenCount ?? 0;
  const completionTokens =
    (usageMetadata?.candidatesTokenCount ?? 0) + reasoningTokens;
  const totalTokens =
    usageMetadata?.totalTokenCount ?? promptTokens + completionTokens;

  return {
    prompt_tokens: promptTokens,
    completion_tokens: completionTokens,
    total_tokens: totalTokens,
    prompt_tokens_details: { cached_tokens: cachedTokens },
    completion_tokens_details: { reasoning_tokens: reasoningTokens },
  };
}

/**
 * Converts a blocking Google AI response into an OpenAI `chat.completion` object.
 */
export function googleResponseToChatCompletion(googleBody, model) {
  const candidate = googleBody?.candidates?.[0];
  const summary = summarizeGoogleParts(candidate?.content?.parts ?? []);

  let content = summary.text;
  for (const img of summary.images) {
    content +=
      (content ? "\n\n" : "") +
      `![Generated image](data:${img.mimeType};base64,${img.data})`;
  }

  const message = {
    role: "assistant",
    content: content || (summary.toolCalls.length > 0 ? null : ""),
  };
  if (summary.reasoning) message.reasoning_content = summary.reasoning;
  if (summary.thoughtSignatures.length > 0) {
    message.reasoning_signature = summary.thoughtSignatures[0];
  }
  if (summary.toolCalls.length > 0) {
    message.tool_calls = summary.toolCalls.map((tc) => ({
      id: tc.id,
      type: "function",
      function: { name: tc.name, arguments: tc.arguments },
    }));
  }

  return {
    id: `chatcmpl-${shortId()}`,
    object: "chat.completion",
    created: Math.floor(Date.now() / 1000),
    model: String(googleBody?.modelVersion ?? model ?? ""),
    choices: [
      {
        index: 0,
        message,
        finish_reason:
          googleFinishToOpenAI(
            candidate?.finishReason,
            summary.toolCalls.length > 0
          ) ?? "stop",
      },
    ],
    usage: buildChatUsage(googleBody?.usageMetadata),
  };
}

/**
 * Stateful streaming transformer: converts Google SSE chunks into OpenAI
 * `chat.completion.chunk` objects.
 */
export function createGoogleToChatCompletionsStream(model) {
  const id = `chatcmpl-${shortId()}`;
  const created = Math.floor(Date.now() / 1000);
  let resolvedModel = model;
  let sentRole = false;
  let hasToolCalls = false;
  let toolIndex = 0;
  let finished = false;
  let lastUsage;

  const makeChunk = (delta, finishReason = null, usage = undefined) => ({
    id,
    object: "chat.completion.chunk",
    created,
    model: resolvedModel,
    choices: delta !== null ? [{ index: 0, delta, finish_reason: finishReason }] : [],
    ...(usage ? { usage } : {}),
  });

  return {
    push(chunk) {
      const out = [];
      if (finished || !chunk || typeof chunk !== "object") return out;

      if (chunk.modelVersion) resolvedModel = chunk.modelVersion;
      if (chunk.usageMetadata) lastUsage = chunk.usageMetadata;

      const candidate = chunk.candidates?.[0];
      if (!candidate) return out;

      const parts = candidate.content?.parts ?? [];
      for (const part of parts) {
        if (typeof part?.text === "string" && part.text) {
          const delta = sentRole ? {} : { role: "assistant" };
          sentRole = true;
          if (part.thought) delta.reasoning_content = part.text;
          else delta.content = part.text;
          out.push(makeChunk(delta));
        }
        if (part?.functionCall?.name) {
          hasToolCalls = true;
          const idx = toolIndex++;
          const delta = sentRole ? {} : { role: "assistant" };
          sentRole = true;
          delta.tool_calls = [
            {
              index: idx,
              id: part.functionCall.id || `call_${shortId()}`,
              type: "function",
              function: {
                name: part.functionCall.name,
                arguments: JSON.stringify(part.functionCall.args ?? {}),
              },
            },
          ];
          out.push(makeChunk(delta));
        }
        if (part?.inlineData?.data && part.inlineData.mimeType?.startsWith("image/")) {
          const delta = sentRole ? {} : { role: "assistant" };
          sentRole = true;
          delta.content = `![Generated image](data:${part.inlineData.mimeType};base64,${part.inlineData.data})`;
          out.push(makeChunk(delta));
        }
      }

      if (candidate.finishReason) {
        finished = true;
        out.push(
          makeChunk(
            {},
            googleFinishToOpenAI(candidate.finishReason, hasToolCalls) ?? "stop"
          )
        );
        if (lastUsage) {
          out.push(makeChunk(null, null, buildChatUsage(lastUsage)));
        }
      }

      return out;
    },

    end() {
      const out = [];
      if (!finished) {
        finished = true;
        out.push(makeChunk({}, hasToolCalls ? "tool_calls" : "stop"));
        if (lastUsage) {
          out.push(makeChunk(null, null, buildChatUsage(lastUsage)));
        }
      }
      return out;
    },
  };
}
