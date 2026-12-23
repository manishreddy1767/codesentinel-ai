/**
 * Controller for pages/settings.html: the "API connection" panel.
 *
 * Saves the API base URL in this browser and the optional key in this tab,
 * then calls /analyses/stats to prove the connection works -
 * that route needs the key when the server sets API_KEY, so a wrong key
 * shows up here rather than on the first analysis.
 */

import { getApiKey, getAnalysisStats, getBaseUrl, getHealth, setApiKey, setBaseUrl } from "./api.js";
import { clear, el } from "./render.js";

const ML_STATUS_TEXT = {
  loaded: "loaded",
  not_loaded: "available, loads on the first C/C++ analysis",
  unavailable: "not available on this server",
  disabled: "disabled (ML_ENABLED=false)",
};

/** "This server" panel: live facts from GET /health, nothing hardcoded. */
async function renderServerStatus() {
  const host = document.getElementById("cs-server-status");
  if (!host) return;
  clear(host);

  let health;
  try {
    health = await getHealth();
  } catch (error) {
    host.appendChild(el("p", "font-body-md text-sm text-error", `Cannot reach the server: ${error.message}`));
    return;
  }

  const checks = health.checks || {};
  const parsers = Object.entries(checks.parsers || {});
  const missing = parsers.filter(([, ok]) => !ok).map(([name]) => name);
  const ml = checks.ml_model || {};
  const rows = [
    ["Status", health.status],
    ["Service", `${health.service} ${health.version}`],
    ["Result storage", checks.storage],
    ["Language parsers", missing.length
      ? `${parsers.length - missing.length} of ${parsers.length} available; missing: ${missing.join(", ")}`
      : `all ${parsers.length} available`],
    ["Model scores", ML_STATUS_TEXT[ml.status] || ml.status || "unknown"],
  ];

  const table = el("table", "w-full text-left font-body-md text-[13px]");
  const body = el("tbody");
  rows.forEach(([label, value]) => {
    const row = el("tr", "border-t border-white/5");
    row.appendChild(el("td", "py-1.5 pr-4 text-on-surface-variant w-48", label));
    row.appendChild(el("td", "py-1.5 text-on-surface", value ?? "—"));
    body.appendChild(row);
  });
  table.appendChild(body);
  host.appendChild(table);
}

function show(status, text, tone) {
  status.textContent = text;
  status.className = `font-body-md text-sm ${
    tone === "error" ? "text-error" : tone === "ok" ? "text-primary-container" : "text-on-surface-variant"
  }`;
}

function init() {
  const form = document.getElementById("cs-connection-form");
  const baseUrl = document.getElementById("cs-base-url");
  const apiKey = document.getElementById("cs-api-key");
  const status = document.getElementById("cs-connection-status");
  if (!form || !baseUrl || !apiKey || !status) return;

  baseUrl.value = getBaseUrl();
  apiKey.value = getApiKey();
  baseUrl.addEventListener("input", () => { apiKey.value = ""; });
  renderServerStatus();

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const url = baseUrl.value.trim().replace(/\/+$/, "");
    if (url && !/^https?:\/\//.test(url)) {
      show(status, "The URL must start with http:// or https://", "error");
      return;
    }
    if (url) {
      const target = new URL(url);
      if (target.username || target.password || target.search || target.hash) {
        show(status, "Use an API address without credentials, query or fragment.", "error");
        return;
      }
      setBaseUrl(url);
      if (getBaseUrl() !== url) {
        show(status, "Could not save the API address.", "error");
        return;
      }
    }
    setApiKey(apiKey.value.trim());

    show(status, "Testing…");
    try {
      const stats = await getAnalysisStats();
      show(status, `Connected — ${stats.total_analyses} stored analyses.`, "ok");
      renderServerStatus();
    } catch (error) {
      const message =
        error.status === 401
          ? "Connected, but the server rejected the API key."
          : error.message || "Could not reach the backend.";
      show(status, message, "error");
    }
  });
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
