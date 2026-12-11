import { config } from "./config.js";

/**
 * Bypass value accepted by Gemini when a historical functionCall lacks a real
 * thoughtSignature (e.g. parallel calls or client-synthesized tool history).
 */
export const DUMMY_THOUGHT_SIGNATURE = "skip_thought_signature_validator";

export function ensureFunctionCallSignatures(parts) {
  for (const part of parts) {
    if (part?.functionCall && !part.thoughtSignature) {
      part.thoughtSignature = DUMMY_THOUGHT_SIGNATURE;
    }
  }
}

/**
 * Prepares a standard JSON Schema for Google's modern `parametersJsonSchema`,
 * `responseJsonSchema`, and Interactions `parameters` fields.
 * Unlike legacy `parameters` (OpenAPI 3.0 subset), `parametersJsonSchema` and
 * `responseJsonSchema` accept standard JSON Schema keywords (`additionalProperties`,
 * `$ref`, `oneOf`, numeric enums, etc.) natively — we only strip `$schema` and
 * ensure function parameter roots declare `type: "object"`.
 */
export function cleanJsonSchema(schema, { requireObjectRoot = false } = {}) {
  if (!schema || typeof schema !== "object") {
    return requireObjectRoot ? { type: "object", properties: {} } : schema;
  }
  const clone = structuredClone(schema);
  const stripMeta = (node) => {
    if (!node || typeof node !== "object") return;
    if (Array.isArray(node)) {
      for (const item of node) stripMeta(item);
      return;
    }
    delete node.$schema;
    for (const val of Object.values(node)) stripMeta(val);
  };
  stripMeta(clone);
  if (requireObjectRoot && !clone.type) {
    clone.type = "object";
  }
  return clone;
}

/**
 * Legacy OpenAPI 3.0 subset sanitizer (kept for callers targeting older relays
 * that still only accept `parameters` / `responseSchema`).
 */
const GOOGLE_SCHEMA_KEYS = new Set([
  "anyOf",
  "default",
  "description",
  "enum",
  "example",
  "format",
  "items",
  "maxItems",
  "maxLength",
  "maxProperties",
  "maximum",
  "minItems",
  "minLength",
  "minProperties",
  "minimum",
  "nullable",
  "pattern",
  "properties",
  "propertyOrdering",
  "required",
  "title",
  "type",
]);

const GOOGLE_SCHEMA_INT64_KEYS = new Set([
  "maxItems",
  "maxLength",
  "maxProperties",
  "minItems",
  "minLength",
  "minProperties",
]);

export function toGoogleToolSchema(value) {
  if (value == null || typeof value !== "object") return value;
  if (Array.isArray(value)) return value.map(toGoogleToolSchema);

  const out = {};
  for (const [rawKey, rawValue] of Object.entries(value)) {
    const key = rawKey === "oneOf" ? "anyOf" : rawKey;
    if (!GOOGLE_SCHEMA_KEYS.has(key)) continue;

    if (key === "type" && Array.isArray(rawValue)) {
      const nonNull = rawValue.filter((t) => t !== "null");
      if (rawValue.includes("null")) out.nullable = true;
      if (nonNull.length > 0) out.type = nonNull[0];
    } else if (key === "properties" && rawValue && typeof rawValue === "object") {
      out.properties = Object.fromEntries(
        Object.entries(rawValue).map(([name, schema]) => [
          name,
          toGoogleToolSchema(schema),
        ])
      );
    } else if (key === "items") {
      out.items = toGoogleToolSchema(rawValue);
    } else if (key === "anyOf" && Array.isArray(rawValue)) {
      out.anyOf = rawValue.map((s) => toGoogleToolSchema(s));
    } else if (key === "required" && Array.isArray(rawValue)) {
      out.required = rawValue.filter((name) => typeof name === "string");
    } else if (key === "enum" && Array.isArray(rawValue)) {
      out.enum = rawValue.map((v) => String(v));
    } else if (GOOGLE_SCHEMA_INT64_KEYS.has(key)) {
      const n = typeof rawValue === "number" ? rawValue : Number(rawValue);
      if (Number.isFinite(n)) out[key] = String(Math.trunc(n));
    } else {
      out[key] = rawValue;
    }
  }

  if (!out.type) {
    if (out.properties) out.type = "object";
    else if (out.items) out.type = "array";
    else if (out.enum?.length) {
      out.type =
        typeof value.enum?.[0] === "number"
          ? Number.isInteger(value.enum[0])
            ? "integer"
            : "number"
          : "string";
    }
  }
  return out;
}

const THINKING_LEVEL_ORDER = ["MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"];

export function supportedThinkingLevels(model) {
  const bare = String(model ?? "")
    .slice(String(model ?? "").lastIndexOf("/") + 1)
    .toLowerCase();
  if (/^gemini-4-(?:neon|hydrogen)(?:[.-]|$)/.test(bare)) {
    return ["LOW", "MEDIUM", "HIGH", "XHIGH"];
  }
  if (/^gemini-4(?:[.-]|$)/.test(bare)) return ["LOW", "MEDIUM", "HIGH"];
  if (/^gemini-3\.[78]-flash/.test(bare)) return ["LOW", "MEDIUM", "HIGH"];
  if (/^gemini-3-pro-preview(?:[.-]|$)/.test(bare)) return ["LOW", "HIGH"];
  if (/^gemini-3\.1-pro/.test(bare)) return ["LOW", "MEDIUM", "HIGH"];
  if (/^gemini-3\.1-flash-lite-image/.test(bare)) return ["MINIMAL", "HIGH"];
  if (/^gemini-3(?:[.-]|$)/.test(bare)) {
    return ["MINIMAL", "LOW", "MEDIUM", "HIGH"];
  }
  if (/^gemini-2\.5/.test(bare)) return ["LOW", "MEDIUM", "HIGH"];
  return THINKING_LEVEL_ORDER;
}

export function clampThinkingLevel(level, model) {
  if (typeof level === "number") return level;
  const normalized = String(level ?? "").trim().toUpperCase();
  const supported = supportedThinkingLevels(model);
  if (supported.includes(normalized)) return normalized;
  const index = THINKING_LEVEL_ORDER.indexOf(normalized);
  if (index === -1) return normalized;
  const notAbove = supported.filter(
    (candidate) => THINKING_LEVEL_ORDER.indexOf(candidate) <= index
  );
  return notAbove[notAbove.length - 1] ?? supported[0];
}

/** Gemini 3.5+ and 4 require thinkingLevel instead of thinkingBudget. */
export function usesThinkingLevel(model) {
  return /gemini-(?:3\.[5-9]|3\.\d{2,}|4)(?:[.-]|$)/i.test(model ?? "");
}

/** Gemini 3.5+ and 4 deprecate/reject temperature, topP, topK. */
export function ignoresSamplingParams(model) {
  return usesThinkingLevel(model);
}

export function budgetToThinkingLevel(budget, model) {
  let level;
  if (budget === "auto" || budget === -1) level = "HIGH";
  else if (!Number.isFinite(Number(budget))) level = "HIGH";
  else if (Number(budget) <= 512) level = "MINIMAL";
  else if (Number(budget) <= 2048) level = "LOW";
  else if (Number(budget) <= 8192) level = "MEDIUM";
  else if (Number(budget) <= 24576) level = "HIGH";
  else level = /gemini-4(?:[.-]|$)/i.test(model ?? "") ? "XHIGH" : "HIGH";
  return clampThinkingLevel(level, model);
}

export function effortToThinkingLevel(effort, model) {
  const normalized = String(effort ?? "").trim().toUpperCase();
  if (!normalized) return undefined;
  let level;
  if (normalized === "NONE" || normalized === "MINIMAL") level = "MINIMAL";
  else if (normalized === "LOW") level = "LOW";
  else if (normalized === "MEDIUM") level = "MEDIUM";
  else if (normalized === "HIGH") level = "HIGH";
  else if (normalized === "XHIGH" || normalized === "MAX") level = "XHIGH";
  else return undefined;
  return clampThinkingLevel(level, model);
}

export function isEffortOff(effort) {
  return ["none", "off", "false", "disabled"].includes(
    String(effort ?? "").trim().toLowerCase()
  );
}

export function normalizeGoogleGenerationConfig(generationConfig, model) {
  if (!generationConfig || typeof generationConfig !== "object") return;
  if (ignoresSamplingParams(model)) {
    delete generationConfig.temperature;
    delete generationConfig.topP;
    delete generationConfig.topK;
  }
  const tc = generationConfig.thinkingConfig;
  if (tc && typeof tc === "object" && usesThinkingLevel(model)) {
    if (tc.thinkingLevel !== undefined) {
      tc.thinkingLevel = clampThinkingLevel(tc.thinkingLevel, model);
    } else if (tc.thinkingBudget !== undefined) {
      tc.thinkingLevel = budgetToThinkingLevel(tc.thinkingBudget, model);
    }
    delete tc.thinkingBudget;
  }
}

export function normalizeModelName(model) {
  const raw = String(model || config.defaultModel || "").trim();
  if (!raw) return "";
  return raw.startsWith("models/") ? raw.slice("models/".length) : raw;
}

export function parseDataUrl(url) {
  if (typeof url !== "string" || !url.startsWith("data:")) return null;
  const match = /^data:([^;,]+)?(?:;charset=[^;,]+)?(;base64)?,([\s\S]*)$/i.exec(
    url
  );
  if (!match) return null;
  const mimeType = match[1] || "application/octet-stream";
  const isBase64 = Boolean(match[2]);
  const payload = match[3] || "";
  const data = isBase64
    ? payload
    : Buffer.from(decodeURIComponent(payload), "utf8").toString("base64");
  return { mimeType, data };
}

export function summarizeGoogleParts(parts) {
  const summary = {
    text: "",
    reasoning: "",
    toolCalls: [],
    images: [],
    thoughtSignatures: [],
  };
  for (const part of parts ?? []) {
    if (typeof part?.thoughtSignature === "string" && part.thoughtSignature) {
      summary.thoughtSignatures.push(part.thoughtSignature);
    }
    if (typeof part?.text === "string") {
      if (part.thought) {
        summary.reasoning += part.text;
      } else {
        summary.text += part.text;
      }
    } else if (part?.functionCall?.name) {
      summary.toolCalls.push({
        id: part.functionCall.id || `call_${summary.toolCalls.length}`,
        name: part.functionCall.name,
        arguments: JSON.stringify(part.functionCall.args ?? {}),
        args: part.functionCall.args ?? {},
      });
    } else if (part?.inlineData?.data) {
      summary.images.push({
        mimeType: part.inlineData.mimeType || "image/png",
        data: part.inlineData.data,
      });
    }
  }
  return summary;
}

const GOOGLE_REFUSAL_EXPLANATIONS = {
  SAFETY: "Response blocked by safety filters.",
  RECITATION: "Response blocked due to recitation policy.",
  LANGUAGE: "Response blocked due to unsupported language.",
  BLOCKLIST: "Response blocked by forbidden terms blocklist.",
  PROHIBITED_CONTENT: "Response blocked due to prohibited content.",
  IMAGE_SAFETY: "Image response blocked by safety filters.",
  SPII: "Response blocked due to sensitive personally identifiable information.",
  MALFORMED_FUNCTION_CALL: "Model produced a malformed function call.",
  OTHER: "Response blocked by upstream.",
};

export function googleRefusalToStopDetails(reason, detail, safetyRatings) {
  const code = String(reason || "OTHER");
  const category = code === "SAFETY" ? "cyber" : "general_harms";
  const base =
    (typeof detail === "string" && detail.trim()) ||
    GOOGLE_REFUSAL_EXPLANATIONS[code] ||
    `Blocked by upstream (${code}).`;
  const hasRatings = Array.isArray(safetyRatings) && safetyRatings.length > 0;
  const withCode = base.includes(code) ? base : `${base} (${code})`;
  return {
    type: "refusal",
    category,
    explanation: hasRatings
      ? `${withCode} ${JSON.stringify(safetyRatings)}`
      : withCode,
  };
}

/**
 * Calls Google's generateContent or streamGenerateContent?alt=sse endpoint.
 */
export async function callGoogleGenerateContent({
  model,
  payload,
  stream,
  apiKey,
  signal,
  apiVersion = config.googleApiVersion,
}) {
  const cleanModel = normalizeModelName(model);
  if (!cleanModel) {
    const err = new Error(
      "Request must include a `model` (or set DEFAULT_MODEL)."
    );
    err.status = 400;
    throw err;
  }
  if (!apiKey) {
    const err = new Error(
      "Missing Google API key. Set GOOGLE_API_KEY / GOOGLE_API_KEYS or pass it in the request."
    );
    err.status = 401;
    throw err;
  }

  const action = stream ? "streamGenerateContent?alt=sse" : "generateContent";
  const url = `${config.googleApiBase}/${apiVersion}/models/${encodeURIComponent(
    cleanModel
  )}:${action}`;

  return fetch(url, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      "x-goog-api-key": apiKey,
      ...(stream ? { accept: "text/event-stream" } : {}),
    },
    body: JSON.stringify(payload),
    signal,
  });
}

/**
 * Calls Google's Interactions API (`POST /{apiVersion}/interactions`).
 */
export async function callGoogleInteractions({
  payload,
  stream,
  apiKey,
  signal,
  apiVersion = config.googleApiVersion,
}) {
  if (!apiKey) {
    const err = new Error(
      "Missing Google API key. Set GOOGLE_API_KEY / GOOGLE_API_KEYS or pass it in the request."
    );
    err.status = 401;
    throw err;
  }

  const url = `${config.googleApiBase}/${apiVersion}/interactions`;
  const body = { ...payload, stream: Boolean(stream) };

  return fetch(url, {
    method: "POST",
    headers: {
      "content-type": "application/json",
      "x-goog-api-key": apiKey,
      accept: stream ? "text/event-stream" : "application/json",
    },
    body: JSON.stringify(body),
    signal,
  });
}

/**
 * Async generator yielding parsed JSON objects from a Google SSE response body.
 * If an SSE `event:` header is present and the parsed JSON lacks `event_type`,
 * attaches `event_type` from the SSE event header (used by Interactions API).
 */
export async function* iterateGoogleSse(readableStream) {
  const reader = readableStream.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let eventName = "";
  let dataLines = [];

  const flushEvent = () => {
    const currentEvent = eventName;
    eventName = "";
    if (dataLines.length === 0) return null;
    const raw = dataLines.join("\n").trim();
    dataLines = [];
    if (!raw || raw === "[DONE]") return null;
    try {
      const parsed = JSON.parse(raw);
      if (
        currentEvent &&
        parsed &&
        typeof parsed === "object" &&
        !parsed.event_type
      ) {
        parsed.event_type = currentEvent;
      }
      return parsed;
    } catch {
      return null;
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let newlineIdx;
      while ((newlineIdx = buffer.indexOf("\n")) !== -1) {
        const line = buffer.slice(0, newlineIdx).replace(/\r$/, "");
        buffer = buffer.slice(newlineIdx + 1);

        if (line === "") {
          const parsed = flushEvent();
          if (parsed !== null) yield parsed;
        } else if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trimStart());
        }
      }
    }

    buffer += decoder.decode();
    if (buffer.trim().startsWith("data:")) {
      dataLines.push(buffer.trim().slice(5).trimStart());
    }
    const trailing = flushEvent();
    if (trailing !== null) yield trailing;
  } finally {
    reader.releaseLock();
  }
}

/**
 * Merges consecutive content turns with the same role.
 */
export function mergeConsecutiveRoles(contents) {
  const merged = [];
  for (const entry of contents) {
    if (!entry?.parts?.length) continue;
    const prev = merged[merged.length - 1];
    if (prev && prev.role === entry.role) {
      prev.parts.push(...entry.parts);
    } else {
      merged.push({ role: entry.role, parts: [...entry.parts] });
    }
  }
  return merged;
}
