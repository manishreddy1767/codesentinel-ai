/**
 * Controller for pages/dashboard.html.
 *
 * Backend health, aggregate statistics over stored analyses, and the five
 * most recent analyses. Nothing is shown that the backend did not return;
 * with no stored analyses the page says so rather than displaying sample
 * figures.
 */

import { getAnalysisStats, getHealth, listAnalyses } from "./api.js";
import { actionButton, el, renderAnalysisTable, renderStats, renderStatus, statsPending } from "./render.js";

async function renderHealth(host) {
  try {
    const health = await getHealth();
    const parsers = Object.entries((health.checks && health.checks.parsers) || {});
    const ready = parsers.filter(([, ok]) => ok).length;
    const status = health.checks?.ml_model?.status;
    const model = {
      loaded: "model loaded",
      not_loaded: "model loads on request",
      disabled: "model disabled",
      unavailable: "model unavailable",
    }[status] || "model status unknown";
    host.textContent =
      `backend ${health.status} · v${health.version} · ` +
      `storage ${health.checks ? health.checks.storage : "?"} · ` +
      `${ready}/${parsers.length} language parsers · ${model}`;
    host.classList.add(health.status === "ok" ? "text-primary-container" : "text-error");
  } catch (error) {
    host.textContent = error.message;
    host.classList.add("text-error");
  }
}

async function init() {
  const container = document.getElementById("cs-results");
  const statsHost = document.getElementById("cs-stats");
  const healthHost = document.getElementById("cs-health");
  if (!container) return;

  if (healthHost) renderHealth(healthHost);
  statsPending(statsHost, true);
  renderStatus(container, { icon: "progress_activity", title: "Loading…" });

  let stats;
  let page;
  try {
    [stats, page] = await Promise.all([getAnalysisStats(), listAnalyses({ limit: 5 })]);
  } catch (error) {
    statsPending(statsHost, false);
    renderStatus(container, {
      icon: error.kind === "offline" ? "cloud_off" : "error",
      title: error.kind === "offline" ? "Backend unreachable" : "Could not load the dashboard",
      message: error.message,
      tone: "error",
    });
    return;
  }

  if (statsHost) renderStats(statsHost, stats);

  if (!page.total) {
    renderStatus(container, {
      icon: "insights",
      title: "No analyses yet",
      message: "Run your first analysis and the totals and recent results will appear here.",
    });
    return;
  }

  renderAnalysisTable(container, page.items, {
    actions: (item) => [
      actionButton("Open", "open_in_new", {
        href: `analysis-results.html?id=${encodeURIComponent(item.analysis_id)}`,
      }),
    ],
  });

  if (page.total > page.items.length) {
    container.appendChild(
      el("p", "font-body-md text-[12px] text-on-surface-variant mt-3",
        `${page.total - page.items.length} older analyses on the History page.`),
    );
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
