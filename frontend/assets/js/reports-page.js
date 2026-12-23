/**
 * Controller for pages/reports.html.
 *
 * Aggregate statistics over every stored analysis (GET /analyses/stats) and a
 * download link per analysis for the Markdown or JSON report the backend
 * renders (GET /analysis/{id}/report). Every number shown is computed by the
 * backend from stored results.
 */

import { getAnalysisStats, listAnalyses, reportAction } from "./api.js";
import { actionButton, renderAnalysisTable, renderPager, renderStats, renderStatus, statsPending } from "./render.js";

async function init(offset = 0) {
  const statsHost = document.getElementById("cs-stats");
  const container = document.getElementById("cs-results");
  if (!container) return;

  renderStatus(container, { icon: "progress_activity", title: "Loading reports…" });

  let stats;
  statsPending(statsHost, true);
  let page;
  try {
    [stats, page] = await Promise.all([getAnalysisStats(), listAnalyses({ limit: 50, offset })]);
  } catch (error) {
    statsPending(statsHost, false);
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
      actionButton("Markdown", "download", { onClick: reportAction(item.analysis_id, "markdown") }),
      actionButton("JSON", "data_object", { onClick: reportAction(item.analysis_id, "json") }),
    ],
  });

  if (page.total > page.items.length || offset) renderPager(container, page, init);
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", () => init());
} else {
  init();
}
