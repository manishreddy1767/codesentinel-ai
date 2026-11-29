/**
 * Shared loader for pages that display one analysis.
 *
 * With `?id=<analysis_id>` the stored result is fetched from the backend
 * (GET /analysis/{id}); without it, the most recent result from this browser
 * session is used. Neither path ever re-runs analysis or shows sample data.
 */

import { getAnalysis } from "./api.js";
import { renderResult, renderStatus } from "./render.js";

export async function showResult(container, { emptyIcon, emptyTitle, emptyMessage }) {
  const id = new URLSearchParams(window.location.search).get("id");

  if (id) {
    renderStatus(container, { icon: "progress_activity", title: "Loading stored analysis…" });
    try {
      renderResult(container, await getAnalysis(id));
    } catch (error) {
      renderStatus(container, {
        icon: error.status === 404 ? "search_off" : "error",
        title: error.status === 404 ? "Analysis not found" : "Could not load analysis",
        message:
          error.status === 404
            ? "It may have been deleted. Stored analyses are listed on the History page."
            : error.message,
        tone: "error",
      });
    }
    return;
  }

  let cached = null;
  try {
    cached = sessionStorage.getItem("codesentinel.lastResult");
  } catch {
    /* Private mode: treated the same as "no result". */
  }

  if (!cached) {
    renderStatus(container, { icon: emptyIcon, title: emptyTitle, message: emptyMessage });
    return;
  }

  try {
    renderResult(container, JSON.parse(cached));
  } catch {
    renderStatus(container, {
      icon: "error",
      title: "Stored result could not be read",
      message: "The cached analysis was malformed. Run the analysis again.",
      tone: "error",
    });
  }
}
