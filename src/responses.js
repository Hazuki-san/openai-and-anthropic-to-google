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

function responsesReasoningToGoogleConfig(reasoning, model) {
  if (!reasoning || typeof reasoning !== "object") return undefined;
  const effort = reasoning.effort;
  if (effort == null) return undefined;

  const off = isEffortOff(effort);
  const levelOnly = usesThinkingLevel(model) || /gemini-3(?:[.-]|$)/i.test(model ?? "");

  if (levelOnly) {
    const level = off
      ? clampThinkingLevel("MINIMAL", model)
      : effortToThinkingLevel(effort, model) ?? clampThinkingLevel("HIGH", model);
    return {
      includeThoughts: !off,
      thinkingLevel: level,
    };
  }

  if (off) {
    return { includeThoughts: false, thinkingBudget: 0 };
  }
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

function responsesContentToGoogleParts(content) {
  if (typeof content === "string") {
    return content ? [{ text: content }] : [];
  }
  if (!Array.isArray(content)) return [];

  const parts = [];
  for (const part of content) {
    if (!part || typeof part !== "object") continue;
    switch (part.type) {
      case "input_text":
      case "output_text":
      case "text":
      case "summary_text":
        if (typeof part.text === "string" && part.text) {
          parts.push({ text: part.text });
        }
        break;
      case "refusal":
        if (typeof part.refusal === "string" && part.refusal) {
          parts.push({ text: part.refusal });
        }
        break;
      case "input_image": {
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
        break;
      }
      case "input_file": {
        if (typeof part.file_data === "string" && part.file_data) {
          const parsed = parseDataUrl(part.file_data);
          if (parsed) {
            if (parsed.mimeType.startsWith("text/")) {
              const decoded = Buffer.from(parsed.data, "base64").toString("utf8");
              parts.push({
                text: `[Attached file: ${part.filename || "file"}]\n${decoded}`,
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
                data: part.file_data,
              },
            });
          }
        } else if (part.file_url) {
          parts.push({
            text: `[Attached file: ${part.filename || "file"} at ${part.file_url}]`,
          });
        }
        break;
      }
    }
  }
  return parts;
}

function responsesToolOutputToGoogle(output) {
  if (typeof output === "string") {
    return { text: output, media: [] };
  }
  if (Array.isArray(output)) {
    const texts = [];
    const media = [];
    for (const part of output) {
      if (typeof part === "string") {
        texts.push(part);
      } else if (
        (part?.type === "input_text" || part?.type === "text") &&
        typeof part.text === "string"
      ) {
        texts.push(part.text);
      } else if (part?.type === "input_image") {
        const url =
          typeof part.image_url === "string"
            ? part.image_url
            : part.image_url?.url;
        const parsed = parseDataUrl(url);
        if (parsed) {
          media.push({
            inlineData: { mimeType: parsed.mimeType, data: parsed.data },
          });
        } else if (url) {
          texts.push(`[image: ${url}]`);
        }
      }
    }
    return { text: texts.join("\n"), media };
  }
  return { text: output == null ? "" : JSON.stringify(output), media: [] };
}

/**
 * Converts an OpenAI `/v1/responses` request body into a Google AI
 * `generateContent` request payload.
 */
export function responsesRequestToGoogle(body) {
  const model = normalizeModelName(body.model);

  let systemText =
    typeof body.instructions === "string" ? body.instructions : "";

  const items =
    typeof body.input === "string"
      ? [{ type: "message", role: "user", content: body.input }]
      : Array.isArray(body.input)
        ? body.input
        : [];

  // Map call_id -> function name for function_call_output turns.
  const callNames = new Map();
  for (const item of items) {
    if (item?.type === "function_call" && item.name) {
      const id = item.call_id || item.id;
      if (id) callNames.set(id, item.name);
    }
  }

  const rawContents = [];
  let pendingSignature;

  for (const item of items) {
    if (!item || typeof item !== "object") continue;

    if (item.type === "reasoning") {
      if (
        typeof item.encrypted_content === "string" &&
        item.encrypted_content
      ) {
        pendingSignature = item.encrypted_content;
      }
      continue;
    }

    if (item.type === "function_call") {
      const fcPart = {
        functionCall: {
          ...(item.call_id || item.id ? { id: item.call_id || item.id } : {}),
          name: item.name,
          args: parseJsonArgs(item.arguments),
        },
      };
      if (pendingSignature) {
        fcPart.thoughtSignature = pendingSignature;
        pendingSignature = undefined;
      }
      ensureFunctionCallSignatures([fcPart]);
      rawContents.push({ role: "model", parts: [fcPart] });
      continue;
    }

    if (item.type === "function_call_output") {
      const callId = item.call_id || "";
      const name = callNames.get(callId) || callId || "function";
      const { text, media } = responsesToolOutputToGoogle(item.output);
      rawContents.push({
        role: "user",
        parts: [
          {
            functionResponse: {
              name,
              ...(callId ? { id: callId } : {}),
              response: { output: text },
              ...(media.length ? { parts: media } : {}),
            },
          },
        ],
      });
      continue;
    }

    // Standard message item (or implicit `{ role, content }`).
    const role = item.role || "user";
    if (role === "system" || role === "developer") {
      const text = responsesContentToGoogleParts(item.content)
        .filter((p) => typeof p.text === "string")
        .map((p) => p.text)
        .join("\n");
      if (text) systemText += (systemText ? "\n" : "") + text;
      continue;
    }

    const googleRole = role === "assistant" ? "model" : "user";
    const parts = responsesContentToGoogleParts(item.content);
    if (googleRole === "model" && pendingSignature) {
      if (parts.length > 0) {
        parts[0].thoughtSignature = pendingSignature;
      } else {
        parts.push({
          text: "",
          thought: true,
          thoughtSignature: pendingSignature,
        });
      }
      pendingSignature = undefined;
    }
    if (parts.length > 0) {
      rawContents.push({ role: googleRole, parts });
    }
  }

  const contents = mergeConsecutiveRoles(rawContents);

  // Tools: function declarations + optional Google Search mapping.
  const functionDeclarations = [];
  let hasWebSearch = false;
  if (Array.isArray(body.tools)) {
    for (const tool of body.tools) {
      if (!tool || typeof tool !== "object") continue;
      if (tool.type === "function") {
        const fn = tool.function ?? tool;
        if (fn?.name) {
          functionDeclarations.push({
            name: fn.name,
            ...(fn.description ? { description: fn.description } : {}),
            parametersJsonSchema: cleanJsonSchema(fn.parameters, {
              requireObjectRoot: true,
            }),
          });
        }
      } else if (
        tool.type === "web_search" ||
        tool.type === "web_search_preview" ||
        tool.type === "web_search_preview_2025_03_11"
      ) {
        hasWebSearch = true;
      }
    }
  }

  const tools = [];
  if (functionDeclarations.length > 0) {
    tools.push({ functionDeclarations });
  }
  if (hasWebSearch) {
    tools.push({ googleSearch: {} });
  }

  // tool_choice -> toolConfig.
  let toolConfig;
  if (body.tool_choice === "auto") {
    toolConfig = { functionCallingConfig: { mode: "AUTO" } };
  } else if (body.tool_choice === "none") {
    toolConfig = { functionCallingConfig: { mode: "NONE" } };
  } else if (body.tool_choice === "required") {
    toolConfig = { functionCallingConfig: { mode: "ANY" } };
  } else if (
    body.tool_choice?.type === "function" &&
    (body.tool_choice.name || body.tool_choice.function?.name)
  ) {
    toolConfig = {
      functionCallingConfig: {
        mode: "ANY",
        allowedFunctionNames: [
          body.tool_choice.name || body.tool_choice.function.name,
        ],
      },
    };
  }

  const generationConfig = {};
  const maxOutput = body.max_output_tokens ?? body.max_tokens;
  if (maxOutput != null) generationConfig.maxOutputTokens = maxOutput;
  if (body.temperature != null) generationConfig.temperature = body.temperature;
  if (body.top_p != null) generationConfig.topP = body.top_p;

  const textFormat = body.text?.format;
  if (textFormat?.type === "json_object") {
    generationConfig.responseMimeType = "application/json";
  } else if (textFormat?.type === "json_schema" && textFormat.schema) {
    generationConfig.responseMimeType = "application/json";
    generationConfig.responseJsonSchema = cleanJsonSchema(textFormat.schema);
  }

  const thinkingConfig = responsesReasoningToGoogleConfig(
    body.reasoning,
    model
  );
  if (thinkingConfig) generationConfig.thinkingConfig = thinkingConfig;

  normalizeGoogleGenerationConfig(generationConfig, model);

  const payload = { contents };
  if (systemText) {
    payload.systemInstruction = { parts: [{ text: systemText }] };
  }
  if (tools.length > 0) payload.tools = tools;
  if (toolConfig) payload.toolConfig = toolConfig;
  if (Object.keys(generationConfig).length > 0) {
    payload.generationConfig = generationConfig;
  }

  return { model, stream: body.stream === true, payload };
}

function buildResponsesUsage(usageMetadata) {
  const inputTokens = usageMetadata?.promptTokenCount ?? 0;
  const cachedTokens = usageMetadata?.cachedContentTokenCount ?? 0;
  const reasoningTokens = usageMetadata?.thoughtsTokenCount ?? 0;
  const outputTokens =
    (usageMetadata?.candidatesTokenCount ?? 0) + reasoningTokens;
  const totalTokens =
    usageMetadata?.totalTokenCount ?? inputTokens + outputTokens;

  return {
    input_tokens: inputTokens,
    input_tokens_details: { cached_tokens: cachedTokens },
    output_tokens: outputTokens,
    output_tokens_details: { reasoning_tokens: reasoningTokens },
    total_tokens: totalTokens,
  };
}

function finishReasonToStatus(finishReason, promptBlocked) {
  if (promptBlocked) {
    return {
      status: "incomplete",
      incomplete_details: { reason: "content_filter" },
    };
  }
  if (finishReason === "MAX_TOKENS" || finishReason === "CONTINUATION") {
    return {
      status: "incomplete",
      incomplete_details: { reason: "max_output_tokens" },
    };
  }
  if (
    finishReason === "SAFETY" ||
    finishReason === "RECITATION" ||
    finishReason === "PROHIBITED_CONTENT" ||
    finishReason === "BLOCKLIST" ||
    finishReason === "SPII"
  ) {
    return {
      status: "incomplete",
      incomplete_details: { reason: "content_filter" },
    };
  }
  return { status: "completed", incomplete_details: null };
}

/**
 * Converts a blocking Google AI response into an OpenAI Responses API object.
 */
export function googleResponseToResponses(googleBody, model) {
  const responseId = `resp_${shortId()}`;
  const createdAt = Math.floor(Date.now() / 1000);
  const candidate = googleBody?.candidates?.[0];
  const promptBlocked =
    !candidate && Boolean(googleBody?.promptFeedback?.blockReason);
  const summary = summarizeGoogleParts(candidate?.content?.parts ?? []);

  const output = [];

  if (summary.reasoning || summary.thoughtSignatures.length > 0) {
    output.push({
      id: `rs_${shortId()}`,
      type: "reasoning",
      status: "completed",
      summary: summary.reasoning
        ? [{ type: "summary_text", text: summary.reasoning }]
        : [],
      ...(summary.thoughtSignatures.length > 0
        ? { encrypted_content: summary.thoughtSignatures[0] }
        : {}),
    });
  }

  if (summary.text) {
    output.push({
      id: `msg_${shortId()}`,
      type: "message",
      role: "assistant",
      status: "completed",
      content: [
        {
          type: "output_text",
          text: summary.text,
          annotations: [],
          logprobs: [],
        },
      ],
    });
  }

  for (const tc of summary.toolCalls) {
    output.push({
      id: `fc_${shortId()}`,
      type: "function_call",
      call_id: tc.id,
      name: tc.name,
      arguments: tc.arguments,
      status: "completed",
    });
  }

  const { status, incomplete_details } = finishReasonToStatus(
    candidate?.finishReason,
    promptBlocked
  );

  return {
    id: responseId,
    object: "response",
    created_at: createdAt,
    status,
    error: null,
    incomplete_details,
    model: String(googleBody?.modelVersion ?? model ?? ""),
    output,
    output_text: summary.text,
    parallel_tool_calls: true,
    usage: buildResponsesUsage(googleBody?.usageMetadata),
    metadata: {},
  };
}

/**
 * Stateful streaming transformer: converts Google SSE JSON chunks into
 * OpenAI Responses API SSE events with monotonic `sequence_number`.
 */
export function createGoogleToResponsesStream(model) {
  const responseId = `resp_${shortId()}`;
  const createdAt = Math.floor(Date.now() / 1000);
  let resolvedModel = model;
  let seq = 0;
  let created = false;
  let completed = false;
  let nextOutputIndex = 0;
  let lastUsage = {};

  // Active reasoning item state
  let reasoningItem = null; // { id, outputIndex, text, signature, closed }
  // Active message item state
  let messageItem = null; // { id, outputIndex, text, closed }
  // Completed output items in emission order
  const outputItems = [];

  const emit = (events, event) => {
    events.push({ ...event, sequence_number: seq++ });
  };

  const ensureCreated = (events) => {
    if (created) return;
    created = true;
    const baseResponse = {
      id: responseId,
      object: "response",
      created_at: createdAt,
      status: "in_progress",
      error: null,
      incomplete_details: null,
      model: resolvedModel,
      output: [],
      parallel_tool_calls: true,
      metadata: {},
    };
    emit(events, { type: "response.created", response: baseResponse });
    emit(events, { type: "response.in_progress", response: baseResponse });
  };

  const ensureReasoningOpen = (events) => {
    if (reasoningItem && !reasoningItem.closed) return reasoningItem;
    ensureCreated(events);
    closeMessage(events);
    const id = `rs_${shortId()}`;
    const outputIndex = nextOutputIndex++;
    reasoningItem = {
      id,
      outputIndex,
      text: "",
      signature: undefined,
      partAdded: false,
      closed: false,
    };
    emit(events, {
      type: "response.output_item.added",
      output_index: outputIndex,
      item: {
        id,
        type: "reasoning",
        status: "in_progress",
        summary: [],
      },
    });
    return reasoningItem;
  };

  const closeReasoning = (events) => {
    if (!reasoningItem || reasoningItem.closed) return;
    reasoningItem.closed = true;
    if (reasoningItem.partAdded) {
      emit(events, {
        type: "response.reasoning_summary_text.done",
        item_id: reasoningItem.id,
        output_index: reasoningItem.outputIndex,
        summary_index: 0,
        text: reasoningItem.text,
      });
      emit(events, {
        type: "response.reasoning_summary_part.done",
        item_id: reasoningItem.id,
        output_index: reasoningItem.outputIndex,
        summary_index: 0,
        part: { type: "summary_text", text: reasoningItem.text },
      });
    }
    const finalItem = {
      id: reasoningItem.id,
      type: "reasoning",
      status: "completed",
      summary: reasoningItem.text
        ? [{ type: "summary_text", text: reasoningItem.text }]
        : [],
      ...(reasoningItem.signature
        ? { encrypted_content: reasoningItem.signature }
        : {}),
    };
    outputItems.push(finalItem);
    emit(events, {
      type: "response.output_item.done",
      output_index: reasoningItem.outputIndex,
      item: finalItem,
    });
  };

  const ensureMessageOpen = (events) => {
    if (messageItem && !messageItem.closed) return messageItem;
    ensureCreated(events);
    closeReasoning(events);
    const id = `msg_${shortId()}`;
    const outputIndex = nextOutputIndex++;
    messageItem = { id, outputIndex, text: "", closed: false };
    emit(events, {
      type: "response.output_item.added",
      output_index: outputIndex,
      item: {
        id,
        type: "message",
        role: "assistant",
        status: "in_progress",
        content: [],
      },
    });
    emit(events, {
      type: "response.content_part.added",
      item_id: id,
      output_index: outputIndex,
      content_index: 0,
      part: { type: "output_text", text: "", annotations: [], logprobs: [] },
    });
    return messageItem;
  };

  const closeMessage = (events) => {
    if (!messageItem || messageItem.closed) return;
    messageItem.closed = true;
    const part = {
      type: "output_text",
      text: messageItem.text,
      annotations: [],
      logprobs: [],
    };
    emit(events, {
      type: "response.output_text.done",
      item_id: messageItem.id,
      output_index: messageItem.outputIndex,
      content_index: 0,
      text: messageItem.text,
      logprobs: [],
    });
    emit(events, {
      type: "response.content_part.done",
      item_id: messageItem.id,
      output_index: messageItem.outputIndex,
      content_index: 0,
      part,
    });
    const finalItem = {
      id: messageItem.id,
      type: "message",
      role: "assistant",
      status: "completed",
      content: [part],
    };
    outputItems.push(finalItem);
    emit(events, {
      type: "response.output_item.done",
      output_index: messageItem.outputIndex,
      item: finalItem,
    });
  };

  const finishResponse = (events, finishReason, promptBlocked = false) => {
    if (completed) return;
    ensureCreated(events);
    closeReasoning(events);
    closeMessage(events);
    completed = true;

    const { status, incomplete_details } = finishReasonToStatus(
      finishReason,
      promptBlocked
    );
    const fullText = outputItems
      .filter((i) => i.type === "message")
      .flatMap((i) => i.content ?? [])
      .map((c) => c.text ?? "")
      .join("");

    const finalResponse = {
      id: responseId,
      object: "response",
      created_at: createdAt,
      status,
      error: null,
      incomplete_details,
      model: resolvedModel,
      output: outputItems,
      output_text: fullText,
      parallel_tool_calls: true,
      usage: buildResponsesUsage(lastUsage),
      metadata: {},
    };

    emit(events, {
      type:
        status === "incomplete" ? "response.incomplete" : "response.completed",
      response: finalResponse,
    });
  };

  return {
    push(chunk) {
      const events = [];
      if (completed || !chunk || typeof chunk !== "object") return events;

      if (chunk.modelVersion) resolvedModel = chunk.modelVersion;
      if (chunk.usageMetadata) lastUsage = chunk.usageMetadata;

      const candidate = chunk.candidates?.[0];
      if (!candidate) {
        if (chunk.promptFeedback?.blockReason) {
          finishResponse(events, chunk.promptFeedback.blockReason, true);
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
            const rs = ensureReasoningOpen(events);
            if (!rs.partAdded) {
              rs.partAdded = true;
              emit(events, {
                type: "response.reasoning_summary_part.added",
                item_id: rs.id,
                output_index: rs.outputIndex,
                summary_index: 0,
                part: { type: "summary_text", text: "" },
              });
            }
            rs.text += part.text;
            emit(events, {
              type: "response.reasoning_summary_text.delta",
              item_id: rs.id,
              output_index: rs.outputIndex,
              summary_index: 0,
              delta: part.text,
            });
            if (signature) rs.signature = signature;
          } else {
            if (signature && reasoningItem && !reasoningItem.closed) {
              reasoningItem.signature = signature;
            }
            const msg = ensureMessageOpen(events);
            msg.text += part.text;
            emit(events, {
              type: "response.output_text.delta",
              item_id: msg.id,
              output_index: msg.outputIndex,
              content_index: 0,
              delta: part.text,
              logprobs: [],
            });
            if (signature && (!reasoningItem || reasoningItem.closed)) {
              const rs = ensureReasoningOpen(events);
              rs.signature = signature;
            }
          }
        } else if (signature) {
          const rs = ensureReasoningOpen(events);
          rs.signature = signature;
        }

        if (part?.functionCall?.name) {
          ensureCreated(events);
          if (signature && reasoningItem && !reasoningItem.closed) {
            reasoningItem.signature = signature;
          }
          closeReasoning(events);
          closeMessage(events);

          const itemId = `fc_${shortId()}`;
          const callId = part.functionCall.id || `call_${shortId()}`;
          const argsStr = JSON.stringify(part.functionCall.args ?? {});
          const outputIndex = nextOutputIndex++;

          emit(events, {
            type: "response.output_item.added",
            output_index: outputIndex,
            item: {
              id: itemId,
              type: "function_call",
              call_id: callId,
              name: part.functionCall.name,
              arguments: "",
              status: "in_progress",
            },
          });
          emit(events, {
            type: "response.function_call_arguments.delta",
            item_id: itemId,
            output_index: outputIndex,
            delta: argsStr,
          });
          emit(events, {
            type: "response.function_call_arguments.done",
            item_id: itemId,
            output_index: outputIndex,
            name: part.functionCall.name,
            arguments: argsStr,
          });
          const finalFc = {
            id: itemId,
            type: "function_call",
            call_id: callId,
            name: part.functionCall.name,
            arguments: argsStr,
            status: "completed",
          };
          outputItems.push(finalFc);
          emit(events, {
            type: "response.output_item.done",
            output_index: outputIndex,
            item: finalFc,
          });
        }
      }

      if (candidate.finishReason) {
        finishResponse(events, candidate.finishReason, false);
      }

      return events;
    },

    end() {
      const events = [];
      if (!completed) {
        finishResponse(events, "STOP", false);
      }
      return events;
    },
  };
}
