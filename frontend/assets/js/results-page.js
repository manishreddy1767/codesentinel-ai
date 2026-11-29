/**
 * Controller for pages/analysis-results.html.
 *
 * Shows `?id=` from the backend store, or else the most recent analysis from
 * this browser session. It deliberately does NOT re-run analysis: the results
 * page should show what was actually produced, not quietly generate something
 * new.
 *
 * The previous version of this page shipped a hardcoded "Buffer Overflow /
 * CWE-120 / 78% security score" report attributed to a "CodeSentinel R-GCN"
 * model that does not exist in this repository. That has been removed.
 */

import { showResult } from "./stored-result.js";

function init() {
  const container = document.getElementById("cs-results");
  if (!container) return;

  showResult(container, {
    emptyIcon: "science",
    emptyTitle: "No analysis in this session",
    emptyMessage:
      "Run an analysis on the Analyze Code page and the result will appear here, " +
      "or open a stored one from the History page. " +
      "This page never shows sample or placeholder findings.",
  });
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
