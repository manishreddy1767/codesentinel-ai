/**
 * CodeSentinel-AI — backend API client.
 *
 * Every network call goes through here so that timeout handling, error
 * shaping and the base-URL setting exist in exactly one place.
 *
 * Error contract: every method either resolves with parsed JSON, or rejects
 * with an ApiError carrying a `kind` the UI can branch on. The UI must never
 * have to parse an error message string to decide what to render.
 */

// Served by the API itself at /ui/ (the Docker image): call the same origin.
// Otherwise (local development, frontend on :5500): the API on :8000.
const DEFAULT_BASE_URL =
  typeof window !== "undefined" && window.location.pathname.startsWith("/ui/")
    ? window.location.origin
    : "http://127.0.0.1:8000";
const DEFAULT_TIMEOUT_MS = 60000;

/** Error with a machine-readable `kind`, so callers never regex a message. */
export class ApiError extends Error {
  constructor(kind, message, { status = null, detail = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.kind = kind; // "offline" | "timeout" | "http" | "malformed"
    this.status = status;
    this.detail = detail;
  }
}

/**
 * Base URL, overridable from the settings page and remembered per browser.
 * Reads are wrapped because localStorage throws in some privacy modes.
 */
export function getBaseUrl() {
  try {
    return localStorage.getItem("codesentinel.apiBaseUrl") || DEFAULT_BASE_URL;
  } catch {
    return DEFAULT_BASE_URL;
  }
}

/** API key for servers started with API_KEY; empty when not needed. */
export function getApiKey() {
  try {
    return localStorage.getItem("codesentinel.apiKey") || "";
  } catch {
    return "";
  }
}

export function setApiKey(key) {
  try {
    if (key) localStorage.setItem("codesentinel.apiKey", key);
    else localStorage.removeItem("codesentinel.apiKey");
  } catch {
    /* Non-fatal: the setting simply will not persist. */
  }
}

export function setBaseUrl(url) {
  try {
    localStorage.setItem("codesentinel.apiBaseUrl", url);
  } catch {
    /* Non-fatal: the setting simply will not persist. */
  }
}

async function request(path, { method = "GET", body, headers, timeoutMs } = {}) {
  const controller = new AbortController();
  const limit = timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const timer = setTimeout(() => controller.abort(), limit);

  let response;

  try {
    response = await fetch(`${getBaseUrl()}${path}`, {
      method,
      body,
      headers: getApiKey() ? { ...(headers || {}), "X-API-Key": getApiKey() } : headers,
      signal: controller.signal,
    });
  } catch (error) {
    clearTimeout(timer);

    // An aborted fetch and an unreachable server both land here, but they
    // need different messages: one is "wait less", the other is "start the
    // backend".
    if (error.name === "AbortError") {
      throw new ApiError(
        "timeout",
        `The backend did not respond within ${Math.round(limit / 1000)}s. ` +
          `Large files can exceed this.`,
      );
    }

    throw new ApiError(
      "offline",
      `Cannot reach the backend at ${getBaseUrl()}. Start it with: ` +
        `uvicorn app.main:app --reload --port 8000 (from the backend/ directory).`,
    );
  } finally {
    clearTimeout(timer);
  }

  let payload = null;

  try {
    payload = await response.json();
  } catch {
    if (response.ok) {
      throw new ApiError("malformed", "The backend returned a non-JSON response.");
    }
  }

  if (!response.ok) {
    // FastAPI puts the useful text in `detail`, which is either a string or a
    // list of validation objects.
    const detail = payload && payload.detail;
    let message;

    if (typeof detail === "string") {
      message = detail;
    } else if (Array.isArray(detail)) {
      message = detail
        .map((d) => d.msg || JSON.stringify(d))
        .join("; ");
    } else {
      message = `Request failed with HTTP ${response.status}.`;
    }

    throw new ApiError("http", message, { status: response.status, detail });
  }

  return payload;
}

export function getHealth() {
  return request("/health", { timeoutMs: 5000 });
}

export function getSupportedLanguages() {
  return request("/supported-languages", { timeoutMs: 10000 });
}

export function analyze({ code, language, filename = null }) {
  return request("/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ code, language, filename }),
  });
}

export function analyzeFile({ file, language = null }) {
  const form = new FormData();
  form.append("file", file);

  if (language) {
    form.append("language", language);
  }

  // No Content-Type header: the browser must set the multipart boundary.
  return request("/analyze/file", { method: "POST", body: form });
}

/** Upload a ZIP archive; every supported source file in it is analyzed. */
export function analyzeRepository({ file }) {
  const form = new FormData();
  form.append("file", file);
  return request("/analyze/repository", {
    method: "POST",
    body: form,
    timeoutMs: 300000,
  });
}

/** One page of stored analyses, newest first. */
export function listAnalyses({ limit = 20, offset = 0, language = "", riskLevel = "" } = {}) {
  const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
  if (language) params.set("language", language);
  if (riskLevel) params.set("risk_level", riskLevel);
  return request(`/analyses?${params}`, { timeoutMs: 10000 });
}

export function getAnalysisStats() {
  return request("/analyses/stats", { timeoutMs: 10000 });
}

export function getAnalysis(id) {
  return request(`/analysis/${encodeURIComponent(id)}`, { timeoutMs: 10000 });
}

/**
 * DELETE returns 204 with no body, which `request()` would treat as a
 * malformed response, so it is handled here.
 */
export async function deleteAnalysis(id) {
  let response;
  try {
    response = await fetch(`${getBaseUrl()}/analysis/${encodeURIComponent(id)}`, {
      method: "DELETE",
    });
  } catch {
    throw new ApiError("offline", `Cannot reach the backend at ${getBaseUrl()}.`);
  }
  if (!response.ok) {
    throw new ApiError("http", `Delete failed with HTTP ${response.status}.`, {
      status: response.status,
    });
  }
}

/** Absolute URL of a downloadable report; used as a link href. */
/**
 * Download a stored report as a file. Fetched rather than linked so the
 * X-API-Key header can be sent when the server requires one.
 */
export async function downloadReport(id, format = "markdown") {
  const key = getApiKey();
  let response;
  try {
    response = await fetch(reportUrl(id, format), { headers: key ? { "X-API-Key": key } : undefined });
  } catch {
    throw new ApiError("offline", "Cannot reach the backend to download the report.");
  }
  if (!response.ok) {
    throw new ApiError("http", `Report download failed (HTTP ${response.status}).`, { status: response.status });
  }
  const blob = await response.blob();
  const match = /filename="?([^";]+)"?/.exec(response.headers.get("content-disposition") || "");
  const name = match ? match[1] : `codesentinel-${id}.${format === "json" ? "json" : "md"}`;
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Report download from a button; failures are shown, not swallowed. */
export function reportAction(id, format = "markdown") {
  return () => downloadReport(id, format).catch((error) => window.alert(error.message));
}

export function reportUrl(id, format = "markdown") {
  return `${getBaseUrl()}/analysis/${encodeURIComponent(id)}/report?format=${encodeURIComponent(format)}`;
}
