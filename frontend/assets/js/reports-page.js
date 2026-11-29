/**
 * Controller for pages/reports.html.
 *
 * Aggregate statistics over every stored analysis (GET /analyses/stats) and a
 * download link per analysis for the Markdown or JSON report the backend
 * renders (GET /analysis/{id}/report). Every number shown is computed by the
 * backend from stored results.
 */

import { getAnalysisStats, listAnalyses, reportUrl } from "./api.js";
import { actionButton, clear, el, renderAnalysisTable, renderStatus, severityBadge } from "./render.js";

function statTile(label, value) {
  const tile = el("div", "rounded-xl bg-white/5 border border-white/10 p-4");
  tile.appendChild(el("p", "font-body-md text-[11px] uppercase tracking-wider text-on-surface-variant mb-1", label));
  tile.appendChild(el("p", "font-headline-md text-[24px] font-bold text-on-surface", value ?? "—"));
  return tile;
}

export function renderStats(container, stats) {
  clear(container);
  const grid = el("div", "grid grid-cols-2 md:grid-cols-4 gap-3 mb-4");
  grid.appendChild(statTile("Analyses", stats.total_analyses));
  grid.appendChild(statTile("Findings", stats.total_findings));
  grid.appendChild(statTile("Avg. score", stats.average_security_score));
  grid.appendChild(statTile("Languages", Object.keys(stats.by_language || {}).length));
  container.appendChild(grid);

  const risks = Object.entries(stats.by_risk_level || {});
  if (risks.length) {
    const row = el("div", "flex flex-wrap items-center gap-2 mb-4 font-body-md text-[12px] text-on-surface-variant");
    row.appendChild(el("span", "", "By risk level:"));
    risks.forEach(([level, count]) => {
      row.appendChild(severityBadge(level));
      row.appendChild(el("span", "mr-2", String(count)));
    });
    container.appendChild(row);
  }
}

async function init() {
  const statsHost = document.getElementById("cs-stats");
  const container = document.getElementById("cs-results");
  if (!container) return;

  renderStatus(container, { icon: "progress_activity", title: "Loading reports…" });

  let stats;
  let page;
  try {
    [stats, page] = await Promise.all([getAnalysisStats(), listAnalyses({ limit: 50 })]);
  } catch (error) {
    renderStatus(container, {
      icon: error.kind === "offline" ? "cloud_off" : "error",
      title: error.kind === "offline" ? "Backend unreachable" : "Could not load reports",
      message: error.message,
      tone: "error",
    });
    return;
  }

  if (statsHost) renderStats(statsHost, stats);

  if (!page.total) {
    renderStatus(container, {
      icon: "description",
      title: "No reports yet",
      message: "Each stored analysis can be downloaded as a report. Run an analysis to create one.",
    });
    return;
  }

  renderAnalysisTable(container, page.items, {
    actions: (item) => [
      actionButton("Markdown", "download", { href: reportUrl(item.analysis_id, "markdown") }),
      actionButton("JSON", "data_object", { href: reportUrl(item.analysis_id, "json") }),
    ],
  });

  if (page.total > page.items.length) {
    container.appendChild(
      el("p", "font-body-md text-[12px] text-on-surface-variant mt-3",
        `Showing the ${page.items.length} most recent of ${page.total}. Older analyses are on the History page.`),
    );
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
