import { config } from "./config.js";

/**
 * Simple round-robin API key pool with per-key cooldowns on rate-limit / auth errors.
 */
export class KeyPool {
  constructor(keys = []) {
    this.entries = [];
    this.cursor = 0;
    this.setKeys(keys);
  }

  setKeys(keys) {
    const unique = [...new Set((keys || []).map((k) => String(k || "").trim()).filter(Boolean))];
    this.entries = unique.map((key) => ({ key, cooldownUntil: 0 }));
    this.cursor = 0;
  }

  get size() {
    return this.entries.length;
  }

  /**
   * Returns the next available key not in `exclude` and not in cooldown.
   * If all non-excluded keys are in cooldown, picks the one whose cooldown
   * expires soonest so requests can still attempt recovery.
   */
  acquire(exclude = new Set()) {
    if (this.entries.length === 0) return null;
    const now = Date.now();
    const n = this.entries.length;

    for (let i = 0; i < n; i++) {
      const idx = (this.cursor + i) % n;
      const entry = this.entries[idx];
      if (exclude.has(entry.key)) continue;
      if (entry.cooldownUntil <= now) {
        this.cursor = (idx + 1) % n;
        return entry.key;
      }
    }

    // All non-excluded keys are cooling down; pick the soonest-to-expire one.
    let best = null;
    for (const entry of this.entries) {
      if (exclude.has(entry.key)) continue;
      if (!best || entry.cooldownUntil < best.cooldownUntil) {
        best = entry;
      }
    }
    return best ? best.key : null;
  }

  markCooldown(key, ms) {
    const entry = this.entries.find((e) => e.key === key);
    if (!entry) return;
    entry.cooldownUntil = Date.now() + Math.max(0, ms);
  }

  /**
   * Executes `fn(apiKey)` with automatic key rotation on 429, 503, 401, or 403.
   * When no pool keys are configured, falls back to `clientKey`.
   */
  async withKey(clientKey, fn) {
    if (this.entries.length === 0) {
      if (!clientKey) {
        const err = new Error(
          "Missing Google API key. Set GOOGLE_API_KEY / GOOGLE_API_KEYS or pass it in the request."
        );
        err.status = 401;
        throw err;
      }
      return fn(clientKey);
    }

    const tried = new Set();
    let lastRes = null;

    while (tried.size < this.entries.length) {
      const key = this.acquire(tried);
      if (!key) break;
      tried.add(key);

      const res = await fn(key);
      if (res.status === 429 || res.status === 503) {
        this.markCooldown(key, config.keyCooldownMs);
        lastRes = res;
        continue;
      }
      if (res.status === 401 || res.status === 403) {
        this.markCooldown(key, config.authCooldownMs);
        lastRes = res;
        continue;
      }
      return res;
    }

    return lastRes;
  }
}

export const keyPool = new KeyPool(config.googleApiKeys);
