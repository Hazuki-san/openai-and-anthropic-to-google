# openai-and-anthropic-to-google

As the name suggests, a minimal, zero-dependency Node.js (ESM, Node 20+) proxy that converts OpenAI and Anthropic formats into Google's Gemini APIs (`generateContent` and `interactions`):

- **`POST /v1/messages`** (Anthropic Messages API) -> Google `generateContent` / `interactions`
- **`POST /v1/messages/count_tokens`** (rough local token count for Anthropic/Claude Code clients)
- **`POST /v1/responses`** (OpenAI Responses API) -> Google `generateContent` / `interactions`
- **`POST /v1/chat/completions`** (OpenAI Chat Completions API) -> Google `generateContent` / `interactions`
- **`POST/GET/DELETE /{v1alpha|v1beta}/interactions`** (native Google Interactions passthrough)
- **`GET /v1/models`** (lists Google Gemini models in OpenAI format)
- **`GET /health`**

Highlights:
- Uses Google's latest **`parametersJsonSchema`** and **`responseJsonSchema`** fields (standard JSON Schema without lossy OpenAPI 3.0 stripping)
- Full **Google Interactions API** support (`steps[]`, `generation_config`, `step.start` / `step.delta` / `step.stop`, auto-routed for `genie-*`, `deep-research-*`, `antigravity-*`, or configured models)
- **Multi-key rotation** (`GOOGLE_API_KEYS`) with automatic cooldown & retry on `429` / `503` / `401` / `403`
- Gemini 2.5 / 3.x / 4.x thinking config normalization (`thinkingLevel` vs `thinkingBudget`, sampling param stripping on 3.5+/4, `thoughtSignature` round-tripping)

## Quick Start

```bash
cp .env.example .env
# Set GOOGLE_API_KEY or GOOGLE_API_KEYS in .env (or pass your Google key in Authorization / x-api-key)
npm start
```

## Configuration (`.env` or environment variables)

| Variable | Default | Description |
| --- | --- | --- |
| `PORT` | `3000` | Port to bind |
| `HOST` | `127.0.0.1` | Host to bind |
| `GOOGLE_API_KEY` | *(empty)* | Single Google AI Studio / Gemini API key |
| `GOOGLE_API_KEYS` | *(empty)* | Comma/whitespace-separated Google API keys for round-robin rotation |
| `GOOGLE_API_BASE` | `https://generativelanguage.googleapis.com` | Upstream base URL |
| `GOOGLE_API_VERSION` | `v1beta` | Upstream API version |
| `USE_INTERACTIONS` | `false` | Route all models to `/{apiVersion}/interactions` |
| `INTERACTIONS_MODELS` | *(empty)* | Comma-separated model names or `prefix*` rules routed to Interactions |
| `KEY_COOLDOWN_MS` | `60000` | Cooldown duration after HTTP 429 / 503 |
| `AUTH_COOLDOWN_MS` | `600000` | Cooldown duration after HTTP 401 / 403 |
| `PROXY_KEY` | *(empty)* | Optional shared secret required from clients (`Authorization: Bearer` or `x-api-key`) |
| `DEFAULT_MODEL` | *(empty)* | Fallback model if a request omits `model` |
| `ALLOW_CLIENT_KEY` | `true` | If no server keys are configured, forward the client's API key to Google |

## Examples

### Anthropic `/v1/messages`

```bash
curl http://127.0.0.1:3000/v1/messages \
  -H "content-type: application/json" \
  -H "x-api-key: $GOOGLE_API_KEY" \
  -d '{
    "model": "gemini-4-neon",
    "max_tokens": 1024,
    "stream": true,
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### OpenAI `/v1/responses`

```bash
curl http://127.0.0.1:3000/v1/responses \
  -H "content-type: application/json" \
  -H "authorization: Bearer $GOOGLE_API_KEY" \
  -d '{
    "model": "gemini-4-neon",
    "stream": true,
    "input": "Hello!"
  }'
```

### OpenAI `/v1/chat/completions`

```bash
curl http://127.0.0.1:3000/v1/chat/completions \
  -H "content-type: application/json" \
  -H "authorization: Bearer $GOOGLE_API_KEY" \
  -d '{
    "model": "gemini-4-neon",
    "stream": true,
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

## Tests

```bash
npm test
```
