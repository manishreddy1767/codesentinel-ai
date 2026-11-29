/**
 * Controller for pages/vulnerability-details.html.
 *
 * Shows the findings of `?id=` from the backend store, or of this session's
 * most recent analysis. It previously rendered a hardcoded CWE-120
 * buffer-overflow write-up, including a fabricated code snippet and
 * explanation, for code the user never submitted.
 */

import { showResult } from "./stored-result.js";

function init() {
  const container = document.getElementById("cs-results");
  if (!container) return;

  showResult(container, {
    emptyIcon: "bug_report",
    emptyTitle: "No finding selected",
    emptyMessage:
      "Run an analysis on the Analyze Code page first. This page only ever " +
      "shows findings returned by the backend.",
  });
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
