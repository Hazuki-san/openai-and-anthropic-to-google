import crypto from "node:crypto";
import {
  budgetToThinkingLevel,
  clampThinkingLevel,
  cleanJsonSchema,
  effortToThinkingLevel,
  ensureFunctionCallSignatures,
  googleRefusalToStopDetails,
  isEffortOff,
  mergeConsecutiveRoles,
  normalizeGoogleGenerationConfig,
  normalizeModelName,
  summarizeGoogleParts,
  usesThinkingLevel,
} from "./google.js";

const STOP_REASON_MAP = {
  STOP: "end_turn",
  MAX_TOKENS: "max_tokens",
  CONTINUATION: "max_tokens",
  SAFETY: "refusal",
  RECITATION: "refusal",
  LANGUAGE: "refusal",
  BLOCKLIST: "refusal",
  PROHIBITED_CONTENT: "refusal",
  IMAGE_SAFETY: "refusal",
  SPII: "refusal",
  MALFORMED_FUNCTION_CALL: "refusal",
  OTHER: "refusal",
};

function anthropicThinkingToGoogleConfig(thinking, model, effort) {
  const levelFor = (level) => clampThinkingLevel(level, model);
  const mappedEffort = effortToThinkingLevel(effort, model);
  if (mappedEffort && /gemini-[34](?:[.-]|$)/i.test(model ?? "")) {
    return {
      includeThoughts: !isEffortOff(effort),
      thinkingLevel: mappedEffort,
    };
  }

  const levelOnly = usesThinkingLevel(model);
  if (thinking === undefined || thinking === null) return undefined;

  if (typeof thinking === "boolean") {
    if (levelOnly) {
      return thinking
        ? { includeThoughts: true, thinkingLevel: levelFor("HIGH") }
        : { includeThoughts: false, thinkingLevel: levelFor("MINIMAL") };
    }
    return thinking
      ? { includeThoughts: true, thinkingBudget: -1 }
      : { includeThoughts: false, thinkingBudget: 0 };
  }

  const type = typeof thinking === "object" ? thinking.type : thinking;
  const normalized = String(type ?? "").toLowerCase();
  if (["false", "disabled", "none", "off"].includes(normalized)) {
    return levelOnly
      ? { includeThoughts: false, thinkingLevel: levelFor("MINIMAL") }
      : { includeThoughts: false, thinkingBudget: 0 };
  }
  if (normalized === "enabled") {
    const budget = Number(thinking.budget_tokens);
    if (levelOnly) {
      return {
        includeThoughts: true,
        thinkingLevel: budgetToThinkingLevel(
          Number.isFinite(budget) && budget > 0 ? budget : "auto",
          model
        ),
      };
    }
    return {
      includeThoughts: true,
      thinkingBudget: Number.isFinite(budget) && budget > 0 ? budget : -1,
    };
  }
  if (normalized) {
    return levelOnly
      ? { includeThoughts: true, thinkingLevel: levelFor("HIGH") }
      : { includeThoughts: true, thinkingBudget: -1 };
  }
  return undefined;
}

function toolResultToTextAndMedia(block, mediaParts) {
  const content = block.content;
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  let text = "";
  for (const b of content) {
    if (b?.type === "text" && typeof b.text === "string") {
      text += (text ? "\n" : "") + b.text;
    } else if (b?.type === "image") {
      const source = b.source;
      if (source?.type === "base64" && source.data) {
        mediaParts.push({
          inlineData: {
            mimeType: source.media_type ?? "image/png",
            data: source.data,
          },
        });
      } else if (source?.url) {
        text += (text ? "\n" : "") + `[image attached by URL: ${source.url}]`;
      }
    }
  }
  return text;
}

/**
 * Converts an Anthropic `/v1/messages` request body into a Google AI
 * `generateContent` request payload.
 */
export function anthropicRequestToGoogle(body) {
  const model = normalizeModelName(body.model);
  const messages = Array.isArray(body.messages) ? body.messages : [];

  let systemText = "";
  if (body.system) {
    if (typeof body.system === "string") {
      systemText = body.system;
    } else if (Array.isArray(body.system)) {
      systemText = body.system
        .filter((b) => b?.type === "text" && typeof b.text === "string")
        .map((b) => b.text)
        .join("\n");
    }
  }

  for (const message of messages) {
    if (message?.role === "system") {
      const value =
        typeof message.content === "string"
          ? message.content
          : Array.isArray(message.content)
            ? message.content
                .filter((b) => b?.type === "text" && typeof b.text === "string")
                .map((b) => b.text)
                .join("\n")
            : "";
      if (value) systemText += (systemText ? "\n" : "") + value;
    }
  }

  // Map tool_use id -> tool name so tool_result can populate functionResponse.name.
  const toolNames = new Map();
  for (const message of messages) {
    if (!Array.isArray(message?.content)) continue;
    for (const block of message.content) {
      if (block?.type === "tool_use" && block.id && block.name) {
        toolNames.set(block.id, block.name);
      }
    }
  }

  const rawContents = [];

  for (const message of messages) {
    if (!message || message.role === "system") continue;
    const role = message.role === "assistant" ? "model" : "user";
    const blocks = Array.isArray(message.content)
      ? message.content
      : [{ type: "text", text: String(message.content ?? "") }];

    let text = "";
    let reasoningSignature;
    const functionCalls = [];
    const functionResponses = [];
    const mediaParts = [];

    for (const block of blocks) {
      if (!block || typeof block !== "object") continue;
      switch (block.type) {
        case "text":
          if (typeof block.text === "string") {
            text += (text ? "\n" : "") + block.text;
          }
          break;
        case "thinking":
        case "redacted_thinking":
          if (typeof block.signature === "string" && block.signature) {
            reasoningSignature = block.signature;
          }
          break;
        case "image": {
          const source = block.source;
          if (source?.type === "base64" && source.data) {
            mediaParts.push({
              inlineData: {
                mimeType: source.media_type ?? "image/png",
                data: source.data,
              },
            });
          } else if (source?.url) {
            text +=
              (text ? "\n\n" : "") + `[image attached by URL: ${source.url}]`;
          }
          break;
        }
        case "document": {
          const source = block.source;
          const title = block.title || "document";
          if (source?.type === "base64" && typeof source.data === "string") {
            const mediaType = source.media_type ?? "application/pdf";
            if (mediaType.startsWith("text/")) {
              const decoded = Buffer.from(source.data, "base64").toString(
                "utf8"
              );
              text +=
                (text ? "\n\n" : "") +
                `[Attached document: ${title}]\n${decoded}\n[/Attached document: ${title}]`;
            } else {
              mediaParts.push({
                inlineData: { mimeType: mediaType, data: source.data },
              });
            }
          } else if (source?.type === "url" && typeof source.url === "string") {
            text +=
              (text ? "\n\n" : "") +
              `[Attached document: ${title} is hosted at ${source.url}]`;
          }
          break;
        }
        case "tool_use":
          if (role === "model" && block.name) {
            functionCalls.push({
              functionCall: {
                ...(block.id ? { id: block.id } : {}),
                name: block.name,
                args: block.input ?? {},
              },
              ...(reasoningSignature
                ? { thoughtSignature: reasoningSignature }
                : {}),
            });
            reasoningSignature = undefined;
          }
          break;
        case "tool_result": {
          if (role !== "user" || !block.tool_use_id) break;
          const name = toolNames.get(block.tool_use_id) ?? block.tool_use_id;
          const resultMedia = [];
          const resultText = toolResultToTextAndMedia(block, resultMedia);
          functionResponses.push({
            functionResponse: {
              name,
              id: block.tool_use_id,
              response: block.is_error
                ? { error: resultText }
                : { output: resultText },
              ...(resultMedia.length ? { parts: resultMedia } : {}),
            },
          });
          break;
        }
      }
    }

    let textSignature;
    if (role === "model" && reasoningSignature) {
      if (functionCalls[0]) {
        functionCalls[0].thoughtSignature = reasoningSignature;
      } else if (text) {
        textSignature = reasoningSignature;
      } else {
        mediaParts.push({
          text: "",
          thought: true,
          thoughtSignature: reasoningSignature,
        });
      }
    }

    const parts = [];
    if (role === "model") {
      ensureFunctionCallSignatures(functionCalls);
      if (text) {
        parts.push(
          textSignature ? { text, thoughtSignature: textSignature } : { text }
        );
      }
      parts.push(...functionCalls);
    } else {
      parts.push(...functionResponses);
      if (text) parts.push({ text });
    }
    parts.push(...mediaParts);
    if (parts.length > 0) {
      rawContents.push({ role, parts });
    }
  }

  const contents = mergeConsecutiveRoles(rawContents);

  const functionDeclarations = Array.isArray(body.tools)
    ? body.tools
        .filter((t) => t?.name)
        .map((t) => ({
          name: t.name,
          ...(t.description ? { description: t.description } : {}),
          parametersJsonSchema: cleanJsonSchema(t.input_schema, {
            requireObjectRoot: true,
          }),
        }))
    : [];
  const tools = functionDeclarations.length
    ? [{ functionDeclarations }]
    : undefined;

  let toolConfig;
  if (body.tool_choice?.type === "auto") {
    toolConfig = { functionCallingConfig: { mode: "AUTO" } };
  } else if (body.tool_choice?.type === "any") {
    toolConfig = {
      functionCallingConfig: {
        mode: "ANY",
        ...(body.tool_choice.name
          ? { allowedFunctionNames: [body.tool_choice.name] }
          : {}),
      },
    };
  } else if (body.tool_choice?.type === "tool" && body.tool_choice.name) {
    toolConfig = {
      functionCallingConfig: {
        mode: "ANY",
        allowedFunctionNames: [body.tool_choice.name],
      },
    };
  } else if (body.tool_choice?.type === "none") {
    toolConfig = { functionCallingConfig: { mode: "NONE" } };
  }

  const effort = body.output_config?.effort ?? body.effort;
  const thinkingConfig = anthropicThinkingToGoogleConfig(
    body.thinking,
    model,
    effort
  );

  const generationConfig = {};
  if (body.max_tokens != null) generationConfig.maxOutputTokens = body.max_tokens;
  if (body.temperature != null) generationConfig.temperature = body.temperature;
  if (body.top_p != null) generationConfig.topP = body.top_p;
  if (body.top_k != null) generationConfig.topK = body.top_k;
  if (Array.isArray(body.stop_sequences) && body.stop_sequences.length > 0) {
    generationConfig.stopSequences = body.stop_sequences.slice(0, 5);
  }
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

function buildAnthropicUsage(usageMetadata) {
  const promptTotal = usageMetadata?.promptTokenCount ?? 0;
  const cached = usageMetadata?.cachedContentTokenCount ?? 0;
  const inputTokens = Math.max(0, promptTotal - cached);
  const outputTokens =
    (usageMetadata?.candidatesTokenCount ?? 0) +
    (usageMetadata?.thoughtsTokenCount ?? 0);
  return {
    input_tokens: inputTokens,
    cache_creation_input_tokens: 0,
    cache_read_input_tokens: cached,
    output_tokens: outputTokens,
  };
}

/**
 * Converts a blocking Google AI response into an Anthropic Message object.
 */
export function googleResponseToAnthropic(googleBody, model) {
  const id = `msg_${crypto.randomUUID().replace(/-/g, "").slice(0, 24)}`;
  const candidate = googleBody?.candidates?.[0];
  const promptBlocked =
    !candidate && Boolean(googleBody?.promptFeedback?.blockReason);
  const summary = summarizeGoogleParts(candidate?.content?.parts ?? []);
  const content = [];

  if (summary.reasoning || summary.thoughtSignatures.length > 0) {
    content.push({
      type: "thinking",
      thinking: summary.reasoning,
      ...(summary.thoughtSignatures.length > 0
        ? { signature: summary.thoughtSignatures[0] }
        : {}),
    });
  }
  if (summary.text) {
    content.push({ type: "text", text: summary.text });
  }
  for (const tc of summary.toolCalls) {
    content.push({
      type: "tool_use",
      id: tc.id.startsWith("toolu_") ? tc.id : `toolu_${tc.id}`,
      name: tc.name,
      input: tc.args ?? {},
    });
  }
  for (const img of summary.images) {
    content.push({
      type: "image",
      source: {
        type: "base64",
        media_type: img.mimeType,
        data: img.data,
      },
    });
  }

  const stopReason = promptBlocked
    ? "refusal"
    : summary.toolCalls.length > 0
      ? "tool_use"
      : (STOP_REASON_MAP[candidate?.finishReason] ?? "end_turn");

  const stopDetails =
    stopReason === "refusal"
      ? promptBlocked
        ? googleRefusalToStopDetails(
            googleBody.promptFeedback.blockReason,
            googleBody.promptFeedback.blockReasonMessage,
            googleBody.promptFeedback.safetyRatings
          )
        : googleRefusalToStopDetails(
            candidate?.finishReason,
            candidate?.finishMessage,
            candidate?.safetyRatings
          )
      : null;

  if (content.length === 0 && stopReason !== "refusal") {
    content.push({ type: "text", text: "" });
  }

  return {
    id,
    type: "message",
    role: "assistant",
    content,
    model: String(googleBody?.modelVersion ?? model ?? ""),
    stop_reason: stopReason,
    stop_sequence: null,
    ...(stopDetails ? { stop_details: stopDetails } : {}),
    usage: buildAnthropicUsage(googleBody?.usageMetadata),
  };
}

/**
 * Stateful streaming transformer: converts Google SSE JSON chunks into
 * Anthropic Messages SSE events.
 */
export function createGoogleToAnthropicStream(model) {
  const msgId = `msg_${crypto.randomUUID().replace(/-/g, "").slice(0, 24)}`;
  let started = false;
  let finished = false;
  let openBlockIndex = -1;
  let openBlockType = null; // "text" | "thinking" | "tool" | null
  let nextBlockIndex = 0;
  let hasToolUse = false;
  let lastUsage = {};
  let resolvedModel = model;

  const ensureStarted = (events) => {
    if (started) return;
    started = true;
    const usage = buildAnthropicUsage(lastUsage);
    events.push({
      type: "message_start",
      message: {
        id: msgId,
        type: "message",
        role: "assistant",
        content: [],
        model: resolvedModel,
        stop_reason: null,
        stop_sequence: null,
        usage: {
          ...usage,
          output_tokens: Math.max(1, usage.output_tokens),
        },
      },
    });
  };

  const closeOpenBlock = (events) => {
    if (openBlockType !== null) {
      events.push({ type: "content_block_stop", index: openBlockIndex });
      openBlockType = null;
    }
  };

  const openBlock = (events, type, contentBlock) => {
    openBlockIndex = nextBlockIndex++;
    openBlockType = type;
    events.push({
      type: "content_block_start",
      index: openBlockIndex,
      content_block: contentBlock,
    });
  };

  const finishMessage = (events, stopReason, stopDetails = null) => {
    if (finished) return;
    ensureStarted(events);
    closeOpenBlock(events);
    const usage = buildAnthropicUsage(lastUsage);
    events.push({
      type: "message_delta",
      delta: {
        stop_reason: stopReason,
        stop_sequence: null,
        ...(stopDetails ? { stop_details: stopDetails } : {}),
      },
      usage: {
        ...usage,
        output_tokens: Math.max(1, usage.output_tokens),
      },
    });
    events.push({ type: "message_stop" });
    finished = true;
  };

  return {
    push(chunk) {
      const events = [];
      if (finished || !chunk || typeof chunk !== "object") return events;

      if (chunk.modelVersion) resolvedModel = chunk.modelVersion;
      if (chunk.usageMetadata) lastUsage = chunk.usageMetadata;

      const candidate = chunk.candidates?.[0];
      if (!candidate) {
        if (chunk.promptFeedback?.blockReason) {
          finishMessage(
            events,
            "refusal",
            googleRefusalToStopDetails(
              chunk.promptFeedback.blockReason,
              chunk.promptFeedback.blockReasonMessage,
              chunk.promptFeedback.safetyRatings
            )
          );
        }
        return events;
      }

      const parts = candidate.content?.parts ?? [];
      for (const part of parts) {
        const signature =
          typeof part?.thoughtSignature === "string" && part.thoughtSignature
            ? part.thoughtSignature
            : undefined;

        if (typeof part?.text === "string" && part.text) {
          if (part.thought) {
            ensureStarted(events);
            if (openBlockType !== "thinking") {
              closeOpenBlock(events);
              openBlock(events, "thinking", { type: "thinking", thinking: "" });
            }
            events.push({
              type: "content_block_delta",
              index: openBlockIndex,
              delta: { type: "thinking_delta", thinking: part.text },
            });
          } else {
            ensureStarted(events);
            if (openBlockType !== "text") {
              closeOpenBlock(events);
              openBlock(events, "text", { type: "text", text: "" });
            }
            events.push({
              type: "content_block_delta",
              index: openBlockIndex,
              delta: { type: "text_delta", text: part.text },
            });
          }
          if (signature) {
            ensureStarted(events);
            if (openBlockType !== "thinking") {
              closeOpenBlock(events);
              openBlock(events, "thinking", { type: "thinking", thinking: "" });
            }
            events.push({
              type: "content_block_delta",
              index: openBlockIndex,
              delta: { type: "signature_delta", signature },
            });
          }
        } else if (signature) {
          ensureStarted(events);
          if (openBlockType !== "thinking") {
            closeOpenBlock(events);
            openBlock(events, "thinking", { type: "thinking", thinking: "" });
          }
          events.push({
            type: "content_block_delta",
            index: openBlockIndex,
            delta: { type: "signature_delta", signature },
          });
        }

        if (part?.functionCall?.name) {
          ensureStarted(events);
          hasToolUse = true;
          closeOpenBlock(events);
          const rawId =
            part.functionCall.id || `${msgId}_${nextBlockIndex}`;
          openBlock(events, "tool", {
            type: "tool_use",
            id: rawId.startsWith("toolu_") ? rawId : `toolu_${rawId}`,
            name: part.functionCall.name,
            input: {},
          });
          events.push({
            type: "content_block_delta",
            index: openBlockIndex,
            delta: {
              type: "input_json_delta",
              partial_json: JSON.stringify(part.functionCall.args ?? {}),
            },
          });
          closeOpenBlock(events);
        }

        if (
          part?.inlineData?.mimeType?.startsWith("image/") &&
          part.inlineData.data
        ) {
          ensureStarted(events);
          closeOpenBlock(events);
          const index = nextBlockIndex++;
          events.push({
            type: "content_block_start",
            index,
            content_block: {
              type: "image",
              source: {
                type: "base64",
                media_type: part.inlineData.mimeType,
                data: part.inlineData.data,
              },
            },
          });
          events.push({ type: "content_block_stop", index });
        }
      }

      if (candidate.finishReason) {
        const stopReason = hasToolUse
          ? "tool_use"
          : (STOP_REASON_MAP[candidate.finishReason] ?? "end_turn");
        const stopDetails =
          stopReason === "refusal"
            ? googleRefusalToStopDetails(
                candidate.finishReason,
                candidate.finishMessage,
                candidate.safetyRatings
              )
            : null;
        finishMessage(events, stopReason, stopDetails);
      }

      return events;
    },

    end() {
      const events = [];
      if (!finished) {
        finishMessage(events, hasToolUse ? "tool_use" : "end_turn", null);
      }
      return events;
    },
  };
}
