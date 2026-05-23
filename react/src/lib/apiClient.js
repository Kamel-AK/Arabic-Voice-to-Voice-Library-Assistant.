const DEFAULT_API_BASE_URL = "/api";

function normalizeBaseUrl(value) {
  const baseUrl = (value || DEFAULT_API_BASE_URL).trim().replace(/\/+$/, "");
  return baseUrl || "";
}

const API_BASE_URL = normalizeBaseUrl(import.meta.env.VITE_API_BASE_URL);

function buildApiUrl(path) {
  const cleanPath = path.startsWith("/") ? path : `/${path}`;
  return `${API_BASE_URL}${cleanPath}`;
}

async function parseResponse(response) {
  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("application/json")
    ? await response.json()
    : await response.text();

  if (response.ok) return payload;

  const detail =
    typeof payload === "object" && payload !== null
      ? payload.detail || payload.message
      : payload;
  throw new Error(detail || `Request failed with status ${response.status}`);
}

async function apiRequest(path, { method = "GET", body, signal, timeoutMs = 12000 } = {}) {
  const controller = new AbortController();
  const timeoutId =
    timeoutMs > 0
      ? window.setTimeout(() => controller.abort(new Error("Request timed out")), timeoutMs)
      : null;

  if (signal) {
    signal.addEventListener("abort", () => controller.abort(signal.reason), { once: true });
  }

  try {
    const response = await fetch(buildApiUrl(path), {
      method,
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal: controller.signal,
      cache: "no-store",
    });

    return await parseResponse(response);
  } finally {
    if (timeoutId) window.clearTimeout(timeoutId);
  }
}

export function buildEventsSocketUrl() {
  const configuredSocketUrl = import.meta.env.VITE_WS_BASE_URL;
  if (configuredSocketUrl) return configuredSocketUrl;

  const eventsPath = `${API_BASE_URL}/ws/events`;
  const url = new URL(eventsPath, window.location.origin);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  return url.toString();
}

export const assistantApi = {
  health: () => apiRequest("/health"),
  status: () => apiRequest("/status"),
  metrics: () => apiRequest("/metrics"),
  start: () => apiRequest("/system/start", { method: "POST", timeoutMs: 20000 }),
  stop: () => apiRequest("/system/stop", { method: "POST", timeoutMs: 20000 }),
  restart: () => apiRequest("/system/restart", { method: "POST", timeoutMs: 20000 }),
  interrupt: () => apiRequest("/system/interrupt", { method: "POST" }),
  submitText: (text) =>
    apiRequest("/turn/text/async", {
      method: "POST",
      body: { text },
      timeoutMs: 20000,
    }),
};
