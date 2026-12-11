import { config } from "./config.js";
import {
  DUMMY_THOUGHT_SIGNATURE,
  budgetToThinkingLevel,
  clampThinkingLevel,
  ignoresSamplingParams,
} from "./google.js";

/** Managed agents are addressed via `agent` rather than `model` on `/interactions`. */
export function isInteractionsAgent(model) {
  if (!model) return false;
  const bare = String(model)
    .slice(String(model).lastIndexOf("/") + 1)
    .toLowerCase();
  return bare.startsWith("deep-research-") || bare.startsWith("antigravity-");
}

/** Models served exclusively via Google's Interactions API. */
export function isInteractionsOnlyModel(model) {
  if (!model) return false;
  const bare = String(model)
    .slice(String(model).lastIndexOf("/") + 1)
    .toLowerCase();
  return bare.startsWith("genie-") || isInteractionsAgent(bare);
}

/**
 * Decides whether a request for `model` should be routed to `POST /{ver}/interactions`
 * instead of `POST /{ver}/models/{model}:generateContent`.
 */
export function shouldUseInteractions(model) {
  if (isInteractionsOnlyModel(model)) return true;
  if (config.useInteractions) return true;
  if (!model || config.interactionsModels.length === 0) return false;

  const bare = String(model)
    .slice(String(model).lastIndexOf("/") + 1)
    .toLowerCase();
  for (const rule of config.interactionsModels) {
    const lower = rule.toLowerCase();
    if (lower === "*") return true;
    if (lower.endsWith("*")) {
      if (bare.startsWith(lower.slice(0, -1))) return true;
    } else if (bare === lower) {
      return true;
    }
  }
  return false;
}

/**
 * Converts a normalized Google `generateContent` request payload into a
 * Google Interactions API (`POST /{ver}/interactions`) payload.
 */
export function generateContentToInteractions({ model, stream, payload }) {
  const steps = [];

  for (const turn of payload.contents ?? []) {
    const role = turn.role === "model" ? "model" : "user";
    const parts = turn.parts ?? [];

    if (role === "model") {
      const contentItems = [];
      for (const part of parts) {
        const sig =
          typeof part.thoughtSignature === "string" &&
          part.thoughtSignature &&
          part.thoughtSignature !== DUMMY_THOUGHT_SIGNATURE
            ? part.thoughtSignature
            : undefined;

        if (part.thought) {
          if (sig || part.text) {
            steps.push({
              type: "thought",
              ...(sig ? { signature: sig } : {}),
              ...(part.text
                ? { summary: [{ type: "text", text: part.text }] }
                : {}),
            });
          }
          continue;
        }

        if (part.functionCall?.name) {
          if (contentItems.length > 0) {
            steps.push({
              type: "model_output",
              content: contentItems.splice(0),
            });
          }
          steps.push({
            type: "function_call",
            id: part.functionCall.id || `call_${steps.length}`,
            name: part.functionCall.name,
            arguments: part.functionCall.args ?? {},
            ...(sig ? { signature: sig } : {}),
          });
          continue;
        }

        if (sig) {
          steps.push({ type: "thought", signature: sig });
        }

        if (typeof part.text === "string" && part.text) {
          contentItems.push({ type: "text", text: part.text });
        } else if (part.inlineData?.data) {
          contentItems.push({
            type: "image",
            data: part.inlineData.data,
            mime_type: part.inlineData.mimeType || "image/png",
          });
        }
      }
      if (contentItems.length > 0) {
        steps.push({ type: "model_output", content: contentItems });
      }
      continue;
    }

    // User turn
    const userContent = [];
    for (const part of parts) {
      if (part.functionResponse) {
        if (userContent.length > 0) {
          steps.push({ type: "user_input", content: userContent.splice(0) });
        }
        const fr = part.functionResponse;
        const isError = fr.response && "error" in fr.response;
        const rawResult = isError
          ? fr.response.error
          : fr.response?.output ?? fr.response ?? "";
        const resultItems = [];
        if (typeof rawResult === "string" && rawResult) {
          resultItems.push({ type: "text", text: rawResult });
        } else if (rawResult !== "") {
          resultItems.push({ type: "text", text: JSON.stringify(rawResult) });
        }
        for (const mp of fr.parts ?? []) {
          if (mp?.inlineData?.data) {
            resultItems.push({
              type: "image",
              data: mp.inlineData.data,
              mime_type: mp.inlineData.mimeType || "image/png",
            });
          }
        }
        steps.push({
          type: "function_result",
          call_id: fr.id || fr.name || `call_${steps.length}`,
          name: fr.name || "function",
          result:
            resultItems.length === 1 && resultItems[0].type === "text"
              ? resultItems[0].text
              : resultItems.length > 0
                ? resultItems
                : "",
          ...(isError ? { is_error: true } : {}),
        });
        continue;
      }

      if (typeof part.text === "string" && part.text) {
        userContent.push({ type: "text", text: part.text });
      } else if (part.inlineData?.data) {
        const mime = part.inlineData.mimeType || "application/octet-stream";
        userContent.push({
          type: mime.startsWith("image/") ? "image" : "document",
          data: part.inlineData.data,
          mime_type: mime,
        });
      }
    }
    if (userContent.length > 0) {
      steps.push({ type: "user_input", content: userContent });
    }
  }

  const systemInstruction = (payload.systemInstruction?.parts ?? [])
    .filter((p) => typeof p?.text === "string")
    .map((p) => p.text)
    .join("\n");

  const tools = [];
  for (const t of payload.tools ?? []) {
    if (Array.isArray(t.functionDeclarations)) {
      for (const fn of t.functionDeclarations) {
        tools.push({
          type: "function",
          name: fn.name,
          ...(fn.description ? { description: fn.description } : {}),
          parameters: fn.parametersJsonSchema ?? fn.parameters ?? {
            type: "object",
            properties: {},
          },
        });
      }
    } else if (t.googleSearch !== undefined) {
      tools.push({ type: "google_search" });
    } else if (t.codeExecution !== undefined) {
      tools.push({ type: "code_execution" });
    } else if (t.urlContext !== undefined) {
      tools.push({ type: "url_context" });
    }
  }

  const gc = payload.generationConfig ?? {};
  const genConfig = {};
  if (gc.maxOutputTokens != null) genConfig.max_output_tokens = gc.maxOutputTokens;
  if (!ignoresSamplingParams(model)) {
    if (gc.temperature != null) genConfig.temperature = gc.temperature;
    if (gc.topP != null) genConfig.top_p = gc.topP;
  }
  if (Array.isArray(gc.stopSequences) && gc.stopSequences.length > 0) {
    genConfig.stop_sequences = gc.stopSequences;
  }

  const tc = gc.thinkingConfig;
  let wantsThinking = false;
  if (tc && typeof tc === "object") {
    let level = tc.thinkingLevel;
    if (level === undefined && tc.thinkingBudget !== undefined) {
      level = budgetToThinkingLevel(tc.thinkingBudget, model);
    }
    if (level !== undefined) {
      const clamped = clampThinkingLevel(level, model);
      genConfig.thinking_level = String(clamped).toLowerCase();
    }
    if (tc.includeThoughts !== undefined) {
      wantsThinking = Boolean(tc.includeThoughts);
      genConfig.thinking_summaries = tc.includeThoughts ? "auto" : "none";
    }
  }

  const fcc = payload.toolConfig?.functionCallingConfig;
  if (fcc) {
    const mode = String(fcc.mode || "AUTO").toLowerCase();
    if (Array.isArray(fcc.allowedFunctionNames) && fcc.allowedFunctionNames.length > 0) {
      genConfig.tool_choice = {
        allowed_tools: {
          mode: mode === "any" ? "any" : "auto",
          tools: fcc.allowedFunctionNames,
        },
      };
    } else {
      genConfig.tool_choice = mode;
    }
  }

  if (stream && tools.some((t) => t.type === "function")) {
    genConfig.stream_function_call_arguments = true;
  }

  const isAgent = isInteractionsAgent(model);
  const out = isAgent ? { agent: model } : { model };
  out.stream = Boolean(stream);
  out.input = steps;
  if (systemInstruction) out.system_instruction = systemInstruction;
  if (tools.length > 0) out.tools = tools;

  if (isAgent) {
    const bare = String(model).slice(String(model).lastIndexOf("/") + 1).toLowerCase();
    if (bare.startsWith("deep-research-") && stream) {
      out.background = true;
      if (wantsThinking) {
        out.agent_config = {
          type: "deep-research",
          thinking_summaries: "auto",
        };
      }
    }
  } else if (Object.keys(genConfig).length > 0) {
    out.generation_config = genConfig;
  }

  if (gc.responseMimeType) out.response_mime_type = gc.responseMimeType;
  if (gc.responseJsonSchema || gc.responseSchema) {
    out.response_format = gc.responseJsonSchema ?? gc.responseSchema;
  }

  return out;
}

function interactionStatusToFinishReason(status) {
  if (
    status === "incomplete" ||
    status === "requires_continuation" ||
    status === "budget_exceeded"
  ) {
    return "MAX_TOKENS";
  }
  if (status === "failed" || status === "cancelled") {
    return "SAFETY";
  }
  return "STOP";
}

function interactionUsageToMetadata(usage) {
  if (!usage || typeof usage !== "object") return undefined;
  return {
    promptTokenCount: usage.total_input_tokens ?? 0,
    cachedContentTokenCount: usage.total_cached_tokens ?? 0,
    candidatesTokenCount: usage.total_output_tokens ?? 0,
    thoughtsTokenCount: usage.total_thought_tokens ?? 0,
    totalTokenCount:
      usage.total_tokens ??
      (usage.total_input_tokens ?? 0) +
        (usage.total_output_tokens ?? 0) +
        (usage.total_thought_tokens ?? 0),
  };
}

/**
 * Converts a blocking Google Interactions API response into a standard
 * `generateContent` response shape so all inbound formatters can consume it.
 */
export function interactionResponseToGenerateContent(body, fallbackModel) {
  const parts = [];
  const steps = Array.isArray(body?.steps) ? body.steps : [];

  for (const step of steps) {
    if (!step || typeof step !== "object") continue;
    if (step.type === "thought") {
      const sig =
        typeof step.signature === "string" && step.signature
          ? step.signature
          : undefined;
      const text = (step.summary ?? [])
        .filter((s) => s?.type === "text" && typeof s.text === "string")
        .map((s) => s.text)
        .join("");
      if (text || sig) {
        parts.push({
          text,
          thought: true,
          ...(sig ? { thoughtSignature: sig } : {}),
        });
      }
    } else if (step.type === "model_output") {
      for (const item of step.content ?? []) {
        if (item?.type === "text" && typeof item.text === "string") {
          parts.push({ text: item.text });
        } else if (item?.type === "image" && item.data) {
          parts.push({
            inlineData: {
              mimeType: item.mime_type || "image/png",
              data: item.data,
            },
          });
        }
      }
    } else if (step.type === "function_call" && step.name) {
      const sig =
        typeof step.signature === "string" && step.signature
          ? step.signature
          : undefined;
      parts.push({
        functionCall: {
          id: step.id || `call_${parts.length}`,
          name: step.name,
          args: step.arguments ?? {},
        },
        ...(sig ? { thoughtSignature: sig } : {}),
      });
    }
  }

  if (parts.length === 0 && typeof body?.output_text === "string" && body.output_text) {
    parts.push({ text: body.output_text });
  }

  return {
    modelVersion: body?.model ?? body?.agent ?? fallbackModel,
    candidates: [
      {
        finishReason: interactionStatusToFinishReason(body?.status),
        ...(body?.error?.message ? { finishMessage: body.error.message } : {}),
        content: { role: "model", parts },
      },
    ],
    usageMetadata: interactionUsageToMetadata(body?.usage),
  };
}

/**
 * Stateful adapter converting Interactions API SSE events (`step.start`,
 * `step.delta`, `step.stop`, `interaction.completed`) into `generateContent`
 * SSE chunks so all inbound streaming transformers work uniformly.
 */
export function createInteractionsToGenerateContentStream(fallbackModel) {
  let resolvedModel = fallbackModel;
  let lastUsage;
  const stepTypes = new Map();
  const pendingTools = new Map(); // stepIndex -> { id, name, initialArgs, argBuf, signature, emitted }

  const flushTool = (stepIndex, chunks) => {
    const tool = pendingTools.get(stepIndex);
    if (!tool || tool.emitted) return;
    tool.emitted = true;

    let args = tool.initialArgs ?? {};
    if (tool.argBuf) {
      try {
        args = JSON.parse(tool.argBuf);
      } catch {
        args = tool.initialArgs ?? {};
      }
    }

    chunks.push({
      modelVersion: resolvedModel,
      candidates: [
        {
          content: {
            role: "model",
            parts: [
              {
                functionCall: { id: tool.id, name: tool.name, args },
                ...(tool.signature ? { thoughtSignature: tool.signature } : {}),
              },
            ],
          },
        },
      ],
      ...(lastUsage ? { usageMetadata: lastUsage } : {}),
    });
  };

  return {
    push(ev) {
      const chunks = [];
      if (!ev || typeof ev !== "object") return chunks;

      const rawUsage = ev.usage ?? ev.step_usage ?? ev.interaction?.usage;
      if (rawUsage) lastUsage = interactionUsageToMetadata(rawUsage);

      const eventType = String(ev.event_type || "");

      switch (eventType) {
        case "interaction.created":
        case "interaction.start": {
          if (ev.interaction?.model) resolvedModel = ev.interaction.model;
          else if (ev.interaction?.agent) resolvedModel = ev.interaction.agent;
          break;
        }

        case "step.start": {
          const idx = Number(ev.index ?? 0);
          const step = ev.step ?? {};
          stepTypes.set(idx, String(step.type || ""));

          if (step.type === "thought") {
            const sig =
              typeof step.signature === "string" && step.signature
                ? step.signature
                : undefined;
            const text = (step.summary ?? [])
              .filter((s) => s?.type === "text" && typeof s.text === "string")
              .map((s) => s.text)
              .join("");
            if (text || sig) {
              chunks.push({
                modelVersion: resolvedModel,
                candidates: [
                  {
                    content: {
                      role: "model",
                      parts: [
                        {
                          text,
                          thought: true,
                          ...(sig ? { thoughtSignature: sig } : {}),
                        },
                      ],
                    },
                  },
                ],
                ...(lastUsage ? { usageMetadata: lastUsage } : {}),
              });
            }
          } else if (step.type === "model_output") {
            const parts = [];
            for (const item of step.content ?? []) {
              if (item?.type === "text" && item.text) {
                parts.push({ text: item.text });
              } else if (item?.type === "image" && item.data) {
                parts.push({
                  inlineData: {
                    mimeType: item.mime_type || "image/png",
                    data: item.data,
                  },
                });
              }
            }
            if (parts.length > 0) {
              chunks.push({
                modelVersion: resolvedModel,
                candidates: [{ content: { role: "model", parts } }],
                ...(lastUsage ? { usageMetadata: lastUsage } : {}),
              });
            }
          } else if (step.type === "function_call" && step.name) {
            pendingTools.set(idx, {
              id: step.id || `call_${idx}`,
              name: step.name,
              initialArgs: step.arguments,
              argBuf: "",
              signature:
                typeof step.signature === "string" && step.signature
                  ? step.signature
                  : undefined,
              emitted: false,
            });
          }
          break;
        }

        case "step.delta": {
          const idx = Number(ev.index ?? 0);
          const delta = ev.delta ?? {};

          if (delta.type === "text" && typeof delta.text === "string" && delta.text) {
            chunks.push({
              modelVersion: resolvedModel,
              candidates: [
                { content: { role: "model", parts: [{ text: delta.text }] } },
              ],
              ...(lastUsage ? { usageMetadata: lastUsage } : {}),
            });
          } else if (
            delta.type === "thought_summary" &&
            delta.content?.type === "text" &&
            delta.content.text
          ) {
            chunks.push({
              modelVersion: resolvedModel,
              candidates: [
                {
                  content: {
                    role: "model",
                    parts: [{ text: delta.content.text, thought: true }],
                  },
                },
              ],
              ...(lastUsage ? { usageMetadata: lastUsage } : {}),
            });
          } else if (
            delta.type === "thought_signature" &&
            typeof delta.signature === "string" &&
            delta.signature
          ) {
            const tool =
              stepTypes.get(idx) === "function_call"
                ? pendingTools.get(idx)
                : undefined;
            if (tool && !tool.emitted && !tool.signature) {
              tool.signature = delta.signature;
            } else {
              chunks.push({
                modelVersion: resolvedModel,
                candidates: [
                  {
                    content: {
                      role: "model",
                      parts: [
                        {
                          text: "",
                          thought: true,
                          thoughtSignature: delta.signature,
                        },
                      ],
                    },
                  },
                ],
                ...(lastUsage ? { usageMetadata: lastUsage } : {}),
              });
            }
          } else if (
            delta.type === "arguments_delta" &&
            typeof delta.arguments === "string"
          ) {
            const tool = pendingTools.get(idx);
            if (tool && !tool.emitted) {
              tool.argBuf += delta.arguments;
            }
          } else if (delta.type === "image" && delta.data) {
            chunks.push({
              modelVersion: resolvedModel,
              candidates: [
                {
                  content: {
                    role: "model",
                    parts: [
                      {
                        inlineData: {
                          mimeType: delta.mime_type || "image/png",
                          data: delta.data,
                        },
                      },
                    ],
                  },
                },
              ],
              ...(lastUsage ? { usageMetadata: lastUsage } : {}),
            });
          }
          break;
        }

        case "step.stop": {
          const idx = Number(ev.index ?? 0);
          flushTool(idx, chunks);
          break;
        }

        case "interaction.completed":
        case "interaction.complete":
        case "interaction.failed": {
          for (const idx of pendingTools.keys()) {
            flushTool(idx, chunks);
          }
          const interaction = ev.interaction ?? {};
          const status =
            interaction.status ??
            (eventType === "interaction.failed" ? "failed" : "completed");
          chunks.push({
            modelVersion: resolvedModel,
            candidates: [
              {
                finishReason: interactionStatusToFinishReason(status),
                ...(interaction.error?.message
                  ? { finishMessage: interaction.error.message }
                  : {}),
                content: { role: "model", parts: [] },
              },
            ],
            ...(lastUsage ? { usageMetadata: lastUsage } : {}),
          });
          break;
        }

        case "error": {
          throw new Error(
            ev.error?.message || "Upstream Interactions API error."
          );
        }
      }

      return chunks;
    },

    end() {
      const chunks = [];
      for (const idx of pendingTools.keys()) {
        flushTool(idx, chunks);
      }
      return chunks;
    },
  };
}
