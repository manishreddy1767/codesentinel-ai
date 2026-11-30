/**
 * Controller for pages/history.html.
 *
 * Lists analyses stored by the backend (GET /analyses), newest first, with
 * language / risk filters and pagination. Each row can be opened on the
 * results page, downloaded as a report, or deleted.
 */

import { deleteAnalysis, getSupportedLanguages, listAnalyses, reportAction } from "./api.js";
import { actionButton, clear, el, renderAnalysisTable, renderStatus } from "./render.js";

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

function renderPager(container, page) {
  const pager = el("div", "flex items-center justify-between mt-3 font-body-md text-[12px] text-on-surface-variant");
  const first = page.total ? page.offset + 1 : 0;
  const last = Math.min(page.offset + page.items.length, page.total);
  pager.appendChild(el("span", "", `${first}–${last} of ${page.total}`));

  const buttons = el("div", "flex gap-2");
  const prev = actionButton("Newer", "chevron_left", {
    onClick: () => { state.offset = Math.max(0, state.offset - PAGE_SIZE); load(); },
  });
  const next = actionButton("Older", "chevron_right", {
    onClick: () => { state.offset += PAGE_SIZE; load(); },
  });
  prev.disabled = page.offset === 0;
  next.disabled = last >= page.total;
  [prev, next].forEach((b) => { if (b.disabled) b.classList.add("opacity-40", "cursor-not-allowed"); });
  buttons.appendChild(prev);
  buttons.appendChild(next);
  pager.appendChild(buttons);
  container.appendChild(pager);
}

async function load() {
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
    errorStatus(container, error);
    return;
  }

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
          if (!window.confirm("Delete this stored analysis? This cannot be undone.")) return;
          try {
            await deleteAnalysis(item.analysis_id);
            load();
          } catch (error) {
            errorStatus(container, error);
          }
        },
      }),
    ],
  });
  renderPager(container, page);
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

  const languageFilter = makeSelect("Language", [["", "All"], ...FALLBACK_LANGUAGES], "language");
  host.appendChild(languageFilter);
  // Replace the fallback with the backend's own list, so a language added
  // there shows up here without editing this file.
  getSupportedLanguages()
    .then((data) => {
      const select = languageFilter.querySelector("select");
      const current = select.value;
      select.replaceChildren();
      [["", "All"], ...data.languages.map((l) => [l.id, l.label])].forEach(([value, text]) => {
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
