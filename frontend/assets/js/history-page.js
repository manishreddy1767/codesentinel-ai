/**
 * Controller for pages/history.html.
 *
 * Lists analyses stored by the backend (GET /analyses), newest first, with
 * language / risk filters and pagination. Each row can be opened on the
 * results page, downloaded as a report, or deleted.
 */

import { deleteAnalysis, getSupportedLanguages, listAnalyses, reportAction } from "./api.js";
import { confirmAction, notify } from "./components.js";
import { actionButton, clear, el, renderAnalysisTable, renderPager, renderStatus } from "./render.js";

const PAGE_SIZE = 20;
const state = { offset: 0, language: "", riskLevel: "" };

function errorStatus(container, error) {
  renderStatus(container, {
    icon: error.kind === "offline" ? "cloud_off" : "error",
    title: error.kind === "offline" ? "Backend unreachable" : "Could not load history",
    message: error.message,
    tone: "error",
  });
}

let requestId = 0;

async function load() {
  const current = ++requestId;
  const container = document.getElementById("cs-results");
  renderStatus(container, { icon: "progress_activity", title: "Loading history…" });

  let page;
  try {
    page = await listAnalyses({
      limit: PAGE_SIZE,
      offset: state.offset,
      language: state.language,
      riskLevel: state.riskLevel,
    });
  } catch (error) {
    if (current === requestId) errorStatus(container, error);
    return;
  }

  if (current !== requestId) return;
  if (!page.total) {
    renderStatus(container, {
      icon: "history",
      title: state.language || state.riskLevel ? "No analyses match these filters" : "No analyses yet",
      message: "Analyses run on the Analyze Code or Repository Analysis pages are stored and listed here.",
    });
    return;
  }

  // Deleting the last row of a later page would otherwise show an empty page.
  if (!page.items.length && state.offset > 0) {
    state.offset = Math.max(0, state.offset - PAGE_SIZE);
    load();
    return;
  }

  renderAnalysisTable(container, page.items, {
    actions: (item) => [
      actionButton("Open", "open_in_new", {
        href: `analysis-results.html?id=${encodeURIComponent(item.analysis_id)}`,
      }),
      actionButton("Report", "download", { onClick: reportAction(item.analysis_id) }),
      actionButton("Delete", "delete", {
        tone: "danger",
        onClick: async () => {
          if (!await confirmAction("Delete analysis?", "This permanently removes the stored result.", "Delete")) return;
          try {
            await deleteAnalysis(item.analysis_id);
            notify("Analysis deleted.");
            load();
          } catch (error) {
            notify(error.message, true);
          }
        },
      }),
    ],
  });
  renderPager(container, page, offset => { state.offset = offset; load(); });
}

// Used only if /supported-languages cannot be reached.
const FALLBACK_LANGUAGES = [["c", "C"], ["cpp", "C++"], ["python", "Python"], ["javascript", "JavaScript"], ["java", "Java"], ["typescript", "TypeScript"], ["go", "Go"], ["rust", "Rust"], ["csharp", "C#"], ["php", "PHP"], ["ruby", "Ruby"], ["kotlin", "Kotlin"], ["swift", "Swift"]];

function buildFilters() {
  const host = document.getElementById("cs-filters");
  if (!host) return;
  clear(host);

  const makeSelect = (label, options, key) => {
    const wrap = el("label", "flex items-center gap-2 font-body-md text-[12px] text-on-surface-variant");
    wrap.appendChild(el("span", "", label));
    const select = el("select", "bg-black/40 border border-white/15 rounded px-2 py-1 text-on-surface text-[12px]");
    options.forEach(([value, text]) => {
      const option = el("option", "", text);
      option.value = value;
      select.appendChild(option);
    });
    select.addEventListener("change", () => {
      state[key] = select.value;
      state.offset = 0;
      load();
    });
    wrap.appendChild(select);
    return wrap;
  };

  const groups = [["", "All"], ["multi", "Multiple languages"]];
  const languageFilter = makeSelect("Language", [...groups, ...FALLBACK_LANGUAGES], "language");
  host.appendChild(languageFilter);
  // Replace the fallback with the backend's own list, so a language added
  // there shows up here without editing this file.
  getSupportedLanguages()
    .then((data) => {
      const select = languageFilter.querySelector("select");
      const current = select.value;
      select.replaceChildren();
      [...groups, ...data.languages.map((l) => [l.id, l.label])].forEach(([value, text]) => {
        const option = el("option", "", text);
        option.value = value;
        select.appendChild(option);
      });
      select.value = current;
    })
    .catch(() => { /* keep the fallback list */ });
  host.appendChild(makeSelect("Risk", [
    ["", "All"], ["CRITICAL", "Critical"], ["HIGH", "High"], ["MEDIUM", "Medium"], ["LOW", "Low"],
  ], "riskLevel"));
}

function init() {
  if (!document.getElementById("cs-results")) return;
  buildFilters();
  load();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
