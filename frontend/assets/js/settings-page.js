/**
 * Controller for pages/settings.html: the "API connection" panel.
 *
 * Saves the API base URL and the optional API key in this browser
 * (localStorage), then calls /analyses/stats to prove the connection works -
 * that route needs the key when the server sets API_KEY, so a wrong key
 * shows up here rather than on the first analysis.
 */

import { getApiKey, getAnalysisStats, getBaseUrl, setApiKey, setBaseUrl } from "./api.js";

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

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const url = baseUrl.value.trim().replace(/\/+$/, "");
    if (url && !/^https?:\/\//.test(url)) {
      show(status, "The URL must start with http:// or https://", "error");
      return;
    }
    if (url) setBaseUrl(url);
    setApiKey(apiKey.value.trim());

    show(status, "Testing…");
    try {
      const stats = await getAnalysisStats();
      show(status, `Connected — ${stats.total_analyses} stored analyses.`, "ok");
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
