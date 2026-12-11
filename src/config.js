import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");

/**
 * Minimal .env loader so the proxy needs zero dependencies.
 * Existing process.env variables always take precedence.
 */
function loadDotEnv() {
  const envPath = path.join(rootDir, ".env");
  if (!fs.existsSync(envPath)) return;
  const content = fs.readFileSync(envPath, "utf8");
  for (const rawLine of content.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    const eq = line.indexOf("=");
    if (eq === -1) continue;
    const key = line.slice(0, eq).trim();
    if (!key || process.env[key] !== undefined) continue;
    let value = line.slice(eq + 1).trim();
    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1);
    }
    process.env[key] = value;
  }
}

loadDotEnv();

function parseList(raw) {
  return String(raw || "")
    .split(/[\s,]+/)
    .map((s) => s.trim())
    .filter(Boolean);
}

const configuredKeys = [
  ...parseList(process.env.GOOGLE_API_KEYS),
  ...(process.env.GOOGLE_API_KEY ? [process.env.GOOGLE_API_KEY.trim()] : []),
].filter((k, idx, arr) => k && arr.indexOf(k) === idx);

export const config = {
  port: Number(process.env.PORT || 3000),
  host: process.env.HOST || "127.0.0.1",
  googleApiKeys: configuredKeys,
  googleApiBase: (
    process.env.GOOGLE_API_BASE || "https://generativelanguage.googleapis.com"
  ).replace(/\/+$/, ""),
  googleApiVersion: (process.env.GOOGLE_API_VERSION || "v1beta").replace(
    /^\/+|\/+$/g,
    ""
  ),
  proxyKey: (process.env.PROXY_KEY || "").trim(),
  defaultModel: (process.env.DEFAULT_MODEL || "").trim(),
  allowClientKey: process.env.ALLOW_CLIENT_KEY !== "false",
  maxBodyBytes: Number(process.env.MAX_BODY_BYTES || 50 * 1024 * 1024),
  // Interactions API routing
  useInteractions: process.env.USE_INTERACTIONS === "true",
  interactionsModels: parseList(process.env.INTERACTIONS_MODELS),
  // Key rotation cooldowns
  keyCooldownMs: Number(process.env.KEY_COOLDOWN_MS || 60_000),
  authCooldownMs: Number(process.env.AUTH_COOLDOWN_MS || 600_000),
};
