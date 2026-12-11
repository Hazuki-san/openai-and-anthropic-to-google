import http from "node:http";
import { pathToFileURL } from "node:url";
import { config } from "./config.js";
import { keyPool } from "./key-pool.js";
import {
  callGoogleGenerateContent,
  callGoogleInteractions,
  iterateGoogleSse,
} from "./google.js";
import {
  createInteractionsToGenerateContentStream,
  generateContentToInteractions,
  interactionResponseToGenerateContent,
  shouldUseInteractions,
} from "./interactions.js";
import {
  anthropicRequestToGoogle,
  createGoogleToAnthropicStream,
  googleResponseToAnthropic,
} from "./messages.js";
import {
  createGoogleToResponsesStream,
  googleResponseToResponses,
  responsesRequestToGoogle,
} from "./responses.js";
import {
  chatCompletionsRequestToGoogle,
  createGoogleToChatCompletionsStream,
  googleResponseToChatCompletion,
} from "./chat-completions.js";

function extractClientKey(req) {
  const xApiKey = req.headers["x-api-key"];
  if (typeof xApiKey === "string" && xApiKey.trim()) {
    return xApiKey.trim();
  }
  const googKey = req.headers["x-goog-api-key"];
  if (typeof googKey === "string" && googKey.trim()) {
    return googKey.trim();
  }
  const auth = req.headers.authorization;
  if (typeof auth === "string") {
    const match = /^Bearer\s+(.+)$/i.exec(auth.trim());
    if (match) return match[1].trim();
  }
  return "";
}

function resolveClientFallbackKey(req) {
  return config.allowClientKey ? extractClientKey(req) : "";
}

function sendJson(res, status, data) {
  if (res.headersSent) return;
  const body = JSON.stringify(data);
  res.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "content-length": Buffer.byteLength(body),
    "access-control-allow-origin": "*",
  });
  res.end(body);
}

function sendError(res, status, message, format = "openai") {
  if (format === "anthropic") {
    const type =
      status === 401
        ? "authentication_error"
        : status === 429
          ? "rate_limit_error"
          : status >= 500
            ? "api_error"
            : "invalid_request_error";
    return sendJson(res, status, {
      type: "error",
      error: { type, message },
    });
  }
  return sendJson(res, status, {
    error: {
      message,
      type: status >= 500 ? "server_error" : "invalid_request_error",
      code: status,
    },
  });
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    req.on("data", (chunk) => {
      total += chunk.length;
      if (total > config.maxBodyBytes) {
        const err = new Error("Request body too large.");
        err.status = 413;
        req.destroy();
        reject(err);
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => {
      const raw = Buffer.concat(chunks).toString("utf8").trim();
      if (!raw) return resolve({});
      try {
        resolve(JSON.parse(raw));
      } catch {
        const err = new Error("Invalid JSON request body.");
        err.status = 400;
        reject(err);
      }
    });
    req.on("error", reject);
  });
}

function writeSseEvent(res, eventName, dataObj) {
  const payload = JSON.stringify(dataObj);
  if (eventName) {
    res.write(`event: ${eventName}\ndata: ${payload}\n\n`);
  } else {
    res.write(`data: ${payload}\n\n`);
  }
}

async function parseUpstreamError(upstreamRes) {
  const text = await upstreamRes.text().catch(() => "");
  try {
    const parsed = JSON.parse(text);
    const msg =
      parsed?.error?.message ||
      (Array.isArray(parsed) ? parsed[0]?.error?.message : null) ||
      text;
    return msg || `Upstream returned HTTP ${upstreamRes.status}`;
  } catch {
    return text || `Upstream returned HTTP ${upstreamRes.status}`;
  }
}

async function dispatchGoogleRequest({
  req,
  res,
  model,
  stream,
  payload,
  format,
  blockingTransform,
  createStreamTransform,
  includeEventName = true,
  sseDoneSentinel = false,
}) {
  const useInteractions = shouldUseInteractions(model);
  const clientKey = resolveClientFallbackKey(req);

  const controller = new AbortController();
  req.on("close", () => {
    if (!res.writableEnded) controller.abort();
  });

  const interactionsPayload = useInteractions
    ? generateContentToInteractions({ model, stream, payload })
    : null;

  const upstreamRes = await keyPool.withKey(clientKey, (apiKey) =>
    useInteractions
      ? callGoogleInteractions({
          payload: interactionsPayload,
          stream,
          apiKey,
          signal: controller.signal,
        })
      : callGoogleGenerateContent({
          model,
          payload,
          stream,
          apiKey,
          signal: controller.signal,
        })
  );

  if (!upstreamRes.ok) {
    const msg = await parseUpstreamError(upstreamRes);
    return sendError(res, upstreamRes.status, msg, format);
  }

  if (!stream) {
    const rawBody = await upstreamRes.json();
    const googleBody = useInteractions
      ? interactionResponseToGenerateContent(rawBody, model)
      : rawBody;
    return sendJson(res, 200, blockingTransform(googleBody, model));
  }

  res.writeHead(200, {
    "content-type": "text/event-stream; charset=utf-8",
    "cache-control": "no-cache, no-transform",
    connection: "keep-alive",
    "access-control-allow-origin": "*",
  });

  const transformer = createStreamTransform(model);
  const interactionsAdapter = useInteractions
    ? createInteractionsToGenerateContentStream(model)
    : null;

  const emitEvents = (events) => {
    for (const ev of events) {
      writeSseEvent(res, includeEventName ? ev.type : null, ev);
    }
  };

  try {
    for await (const rawChunk of iterateGoogleSse(upstreamRes.body)) {
      if (interactionsAdapter) {
        for (const syntheticChunk of interactionsAdapter.push(rawChunk)) {
          emitEvents(transformer.push(syntheticChunk));
        }
      } else {
        emitEvents(transformer.push(rawChunk));
      }
    }
    if (interactionsAdapter) {
      for (const syntheticChunk of interactionsAdapter.end()) {
        emitEvents(transformer.push(syntheticChunk));
      }
    }
    emitEvents(transformer.end());
    if (sseDoneSentinel) {
      res.write("data: [DONE]\n\n");
    }
  } catch (err) {
    if (!controller.signal.aborted) {
      if (format === "anthropic") {
        writeSseEvent(res, "error", {
          type: "error",
          error: { type: "api_error", message: err?.message || "Stream error" },
        });
      } else {
        writeSseEvent(res, includeEventName ? "error" : null, {
          error: { message: err?.message || "Stream error", type: "server_error" },
        });
      }
    }
  } finally {
    res.end();
  }
}

async function handleMessages(req, res) {
  const body = await readJsonBody(req);
  const { model, stream, payload } = anthropicRequestToGoogle(body);
  return dispatchGoogleRequest({
    req,
    res,
    model,
    stream,
    payload,
    format: "anthropic",
    blockingTransform: googleResponseToAnthropic,
    createStreamTransform: createGoogleToAnthropicStream,
    includeEventName: true,
  });
}

async function handleResponses(req, res) {
  const body = await readJsonBody(req);
  const { model, stream, payload } = responsesRequestToGoogle(body);
  return dispatchGoogleRequest({
    req,
    res,
    model,
    stream,
    payload,
    format: "openai",
    blockingTransform: googleResponseToResponses,
    createStreamTransform: createGoogleToResponsesStream,
    includeEventName: true,
  });
}

async function handleChatCompletions(req, res) {
  const body = await readJsonBody(req);
  const { model, stream, payload } = chatCompletionsRequestToGoogle(body);
  return dispatchGoogleRequest({
    req,
    res,
    model,
    stream,
    payload,
    format: "openai",
    blockingTransform: googleResponseToChatCompletion,
    createStreamTransform: createGoogleToChatCompletionsStream,
    includeEventName: false,
    sseDoneSentinel: true,
  });
}

async function handleCountTokens(req, res) {
  const body = await readJsonBody(req);
  const approx = Math.max(1, Math.ceil(JSON.stringify(body).length / 4));
  return sendJson(res, 200, { input_tokens: approx });
}

async function handleModels(req, res) {
  const clientKey = resolveClientFallbackKey(req);
  const upstreamRes = await keyPool.withKey(clientKey, (apiKey) =>
    fetch(`${config.googleApiBase}/${config.googleApiVersion}/models`, {
      headers: { "x-goog-api-key": apiKey },
    })
  );
  if (!upstreamRes.ok) {
    const msg = await parseUpstreamError(upstreamRes);
    return sendError(res, upstreamRes.status, msg, "openai");
  }
  const data = await upstreamRes.json();
  const models = (data.models || []).map((m) => ({
    id: String(m.name || "").replace(/^models\//, ""),
    object: "model",
    created: 0,
    owned_by: "google",
  }));
  return sendJson(res, 200, { object: "list", data: models });
}

/**
 * Native Google Interactions passthrough:
 * - POST /:apiVersion/interactions
 * - GET/DELETE /:apiVersion/interactions/:id
 * - POST /:apiVersion/interactions/:id/cancel
 */
async function handleNativeInteractions(req, res, apiVersion, suffixPath = "") {
  const clientKey = resolveClientFallbackKey(req);
  const controller = new AbortController();
  req.on("close", () => {
    if (!res.writableEnded) controller.abort();
  });

  let bodyObj;
  if (req.method === "POST") {
    bodyObj = await readJsonBody(req);
  }
  const isStreaming = req.method === "POST" && bodyObj?.stream === true;

  const upstreamRes = await keyPool.withKey(clientKey, (apiKey) => {
    const url = `${config.googleApiBase}/${apiVersion}/interactions${suffixPath}`;
    return fetch(url, {
      method: req.method,
      headers: {
        "x-goog-api-key": apiKey,
        ...(bodyObj ? { "content-type": "application/json" } : {}),
        accept: isStreaming ? "text/event-stream" : "application/json",
      },
      ...(bodyObj ? { body: JSON.stringify(bodyObj) } : {}),
      signal: controller.signal,
    });
  });

  if (!upstreamRes.ok) {
    const text = await upstreamRes.text().catch(() => "");
    res.writeHead(upstreamRes.status, {
      "content-type":
        upstreamRes.headers.get("content-type") || "application/json",
      "access-control-allow-origin": "*",
    });
    return res.end(text);
  }

  if (isStreaming && upstreamRes.body) {
    res.writeHead(200, {
      "content-type": "text/event-stream; charset=utf-8",
      "cache-control": "no-cache, no-transform",
      connection: "keep-alive",
      "access-control-allow-origin": "*",
    });
    const reader = upstreamRes.body.getReader();
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        res.write(Buffer.from(value));
      }
    } finally {
      reader.releaseLock();
      res.end();
    }
    return;
  }

  const text = await upstreamRes.text();
  res.writeHead(upstreamRes.status, {
    "content-type":
      upstreamRes.headers.get("content-type") || "application/json",
    "access-control-allow-origin": "*",
  });
  res.end(text);
}

export function createServer() {
  return http.createServer(async (req, res) => {
    const url = new URL(
      req.url || "/",
      `http://${req.headers.host || "localhost"}`
    );
    const pathname = url.pathname.replace(/\/+$/, "") || "/";
    const isAnthropicPath = pathname.includes("/messages");

    if (req.method === "OPTIONS") {
      res.writeHead(204, {
        "access-control-allow-origin": "*",
        "access-control-allow-methods": "GET, POST, DELETE, OPTIONS",
        "access-control-allow-headers":
          "authorization, content-type, x-api-key, x-goog-api-key, anthropic-version, anthropic-beta",
      });
      return res.end();
    }

    if (req.method === "GET" && pathname === "/health") {
      return sendJson(res, 200, {
        ok: true,
        keysLoaded: keyPool.size,
      });
    }

    if (config.proxyKey) {
      const provided = extractClientKey(req);
      if (provided !== config.proxyKey) {
        return sendError(
          res,
          401,
          "Invalid or missing proxy key.",
          isAnthropicPath ? "anthropic" : "openai"
        );
      }
    }

    try {
      if (req.method === "GET" && pathname === "/v1/models") {
        return await handleModels(req, res);
      }
      if (
        req.method === "POST" &&
        (pathname === "/v1/messages" || pathname === "/messages")
      ) {
        return await handleMessages(req, res);
      }
      if (
        req.method === "POST" &&
        (pathname === "/v1/messages/count_tokens" ||
          pathname === "/messages/count_tokens")
      ) {
        return await handleCountTokens(req, res);
      }
      if (
        req.method === "POST" &&
        (pathname === "/v1/responses" || pathname === "/responses")
      ) {
        return await handleResponses(req, res);
      }
      if (
        req.method === "POST" &&
        (pathname === "/v1/chat/completions" ||
          pathname === "/chat/completions")
      ) {
        return await handleChatCompletions(req, res);
      }

      // Native Google Interactions API passthrough
      const intMatch = /^\/(v1alpha|v1beta)\/interactions(\/.*)?$/.exec(
        pathname
      );
      if (intMatch) {
        return await handleNativeInteractions(
          req,
          res,
          intMatch[1],
          intMatch[2] || ""
        );
      }

      return sendError(
        res,
        404,
        `Not found: ${req.method} ${pathname}`,
        isAnthropicPath ? "anthropic" : "openai"
      );
    } catch (err) {
      const status = Number(err?.status) || 500;
      const message = err?.message || "Internal proxy error.";
      if (status >= 500) {
        console.error(`[slim-proxy] ${req.method} ${pathname}:`, err);
      }
      return sendError(
        res,
        status,
        message,
        isAnthropicPath ? "anthropic" : "openai"
      );
    }
  });
}

const isMain =
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href;

if (isMain) {
  const server = createServer();
  server.listen(config.port, config.host, () => {
    console.log(
      `[slim-proxy] listening on http://${config.host}:${config.port} -> ${config.googleApiBase}/${config.googleApiVersion} (keys: ${keyPool.size})`
    );
  });
}
