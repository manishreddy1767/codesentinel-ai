/**
 * Rendering helpers for analysis results.
 *
 * Every value that originates from source code or from the backend is written
 * with `textContent`, never `innerHTML`. Analyzed code is attacker-controlled
 * by definition - a tool that renders `<img onerror=...>` from the snippet it
 * is analyzing would be self-XSSing its own operator. The only HTML this file
 * creates is elements it constructs itself.
 */

import { help, icon } from "./components.js";

const SEVERITY_STYLE = {
  CRITICAL: { badge: "badge critical", color: "critical", order: 0 },
  HIGH: { badge: "badge high", color: "high", order: 1 },
  MEDIUM: { badge: "badge medium", color: "medium", order: 2 },
  LOW: { badge: "badge low", color: "low", order: 3 },
  INFO: { badge: "badge info", color: "info", order: 4 },
};

function styleFor(severity) {
  return SEVERITY_STYLE[String(severity || "").toUpperCase()] || SEVERITY_STYLE.INFO;
}

/** Create an element with classes and text. Text is always set safely. */
export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

export function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

/** A centred status block: loading, error, empty, or idle. */
export function renderStatus(container, { icon, title, message, tone = "neutral" }) {
  clear(container);

  const toneClass =
    tone === "error"
      ? "text-error"
      : tone === "success"
        ? "text-primary-container"
        : "text-on-surface-variant";

  const wrap = el("div", "flex flex-col py-12 text-center");
  wrap.setAttribute("role", tone === "error" ? "alert" : "status");

  if (icon) {
    const i = el("span", icon === "progress_activity" ? "spinner" : "status-mark " + toneClass,
      icon === "progress_activity" ? "" : tone === "error" ? "!" : "i");
    i.setAttribute("aria-hidden", "true");
    wrap.appendChild(i);
  }

  wrap.appendChild(el("p", `font-headline-md text-[16px] font-bold ${toneClass}`, title));

  if (message) {
    wrap.appendChild(
      el("p", "font-body-md text-[13px] text-on-surface-variant max-w-md leading-relaxed", message),
    );
  }

  container.appendChild(wrap);
}

export function renderPager(container, page, navigate) {
  const pager = el("div", "flex items-center justify-between mt-3 font-body-md text-[12px] text-on-surface-variant");
  const first = page.total ? page.offset + 1 : 0;
  const last = Math.min(page.offset + page.items.length, page.total);
  pager.appendChild(el("span", "", `${first}–${last} of ${page.total}`));

  const buttons = el("div", "flex gap-2");
  const prev = actionButton("Newer", "chevron_left", {
    onClick: () => navigate(Math.max(0, page.offset - page.limit)),
  });
  const next = actionButton("Older", "chevron_right", {
    onClick: () => navigate(page.offset + page.limit),
  });
  prev.disabled = page.offset === 0;
  next.disabled = last >= page.total;
  [prev, next].forEach((b) => { if (b.disabled) b.classList.add("opacity-40", "cursor-not-allowed"); });
  buttons.appendChild(prev);
  buttons.appendChild(next);
  pager.appendChild(buttons);
  container.appendChild(pager);
}

/** Summary strip: score, risk level, severity counts. */
function renderSummary(result) {
  const risk = result.security_risk || {};
  const counts = risk.severity_counts || {};

  const bar = el("div", "summary flex");

  const score = el("div", "flex items-baseline gap-2");
  score.appendChild(el("span", "font-headline-md text-[28px] font-bold text-on-surface", risk.security_score ?? "—"));
  score.appendChild(el("span", "text-on-surface-variant", "/ 100 static score"));
  score.appendChild(help("About the static score",
    "Higher scores mean fewer static penalties. Model scores are separate. A perfect score does not guarantee safety.",
    "static-score-help"));
  bar.appendChild(score);

  const level = String(risk.risk_level || "UNKNOWN").toUpperCase();
  bar.appendChild(
    el("span", styleFor(level).badge, level + " RISK"),
  );

  const total = (result.vulnerabilities || []).length;
  bar.appendChild(
    el("span", "font-body-md text-[13px] text-on-surface-variant",
      `${total} static finding${total === 1 ? "" : "s"}`),
  );

  Object.entries(counts)
    .filter(([, n]) => n > 0)
    .forEach(([severity, n]) => {
      bar.appendChild(
        el("span", `px-2 py-0.5 rounded border text-[11px] font-medium ${styleFor(severity).badge}`,
          `${severity} ${n}`),
      );
    });

  const meta = el("div", "ml-auto font-code-md text-[11px] text-on-surface-variant/70");
  meta.textContent = [result.filename, result.language, String(result.analysis_id || "").slice(0, 8)]
    .filter(Boolean).join(" · ");
  bar.appendChild(meta);

  return bar;
}

/** One finding card. */
function renderFinding(vulnerability, index) {
  const severity = String(vulnerability.severity || "INFO").toUpperCase();
  const card = el("article", "finding mb-3 " + styleFor(severity).color);

  const head = el("div", "flex items-start gap-3 mb-2");
  head.appendChild(
    el("span", `px-2 py-0.5 rounded border text-[11px] font-bold shrink-0 ${styleFor(severity).badge}`, severity),
  );

  const titleText =
    vulnerability.title || vulnerability.type || `Finding ${index + 1}`;
  head.appendChild(el("h4", "font-headline-md text-[15px] font-bold text-on-surface flex-1", titleText));

  if (typeof vulnerability.confidence === "number") {
    head.appendChild(
      el("span", "font-code-md text-[11px] text-on-surface-variant shrink-0",
        `heuristic confidence ${vulnerability.confidence.toFixed(2)}`),
    );
  }

  card.appendChild(head);

  // Location / CWE / detector chips
  const chips = el("div", "flex flex-wrap gap-2 mb-2");

  if (vulnerability.file) {
    chips.appendChild(el("span", "font-code-md text-[11px] text-on-surface", vulnerability.file));
  }
  if (vulnerability.line !== null && vulnerability.line !== undefined) {
    chips.appendChild(el("span", "font-code-md text-[11px] text-on-surface-variant", `line ${vulnerability.line}`));
  }
  if (vulnerability.function) {
    chips.appendChild(el("span", "font-code-md text-[11px] text-on-surface-variant", `fn ${vulnerability.function}`));
  }
  if (vulnerability.cwe) {
    chips.appendChild(el("span", "font-code-md text-[11px] text-[#ffb59a]", vulnerability.cwe));
  }
  if (vulnerability.type) {
    chips.appendChild(el("span", "font-code-md text-[11px] text-primary-container/80", vulnerability.type));
  }
  if (vulnerability.sink) {
    chips.appendChild(el("span", "font-code-md text-[11px] text-on-surface-variant", `sink: ${vulnerability.sink}`));
  }

  if (chips.childNodes.length) card.appendChild(chips);

  if (vulnerability.description) {
    card.appendChild(
      el("p", "font-body-md text-[13px] text-on-surface-variant leading-relaxed mb-2",
        vulnerability.description),
    );
  }

  // Offending code: textContent only.
  if (vulnerability.code) {
    const pre = el("pre", "font-code-md text-[12px] bg-black/40 border border-white/10 rounded p-2 overflow-x-auto mb-2");
    pre.appendChild(el("code", "text-[#e5e2e1]", vulnerability.code));
    card.appendChild(pre);
  }

  if (vulnerability.recommendation) {
    const rec = el("div", "flex gap-2 items-start");
    rec.appendChild(el("strong", "recommendation", "Recommendation"));
    rec.appendChild(
      el("p", "font-body-md text-[12px] text-on-surface-variant leading-relaxed",
        vulnerability.recommendation),
    );
    card.appendChild(rec);
  }

  const nodes = vulnerability.cpg_nodes || [];
  if (nodes.length) {
    card.appendChild(
      el("p", "font-code-md text-[11px] text-on-surface-variant/60 mt-2",
        `linked to ${nodes.length} code-property-graph node${nodes.length === 1 ? "" : "s"}`),
    );
  }

  return card;
}

/**
 * Per-function scores. Kept visually separate from the findings:
 * the model is a ranking signal for review, not a detector, and it does not
 * change the security score above it. Returns null when the analysis carries
 * no ML section at all (repository uploads, older stored results).
 */
export function renderMLPanel(result) {
  const ml = result.ml_prediction;
  if (!ml) return null;

  const panel = el("div", "rounded-xl bg-white/5 border border-white/10 p-4 mb-4");
  panel.setAttribute("data-cs-ml", ml.available ? "available" : "unavailable");

  const head = el("div", "flex flex-wrap items-center gap-2 mb-2");
  const staticOnly = result.capabilities?.ml_policy === "static_only";
  head.appendChild(el("span", "font-headline-md text-[14px] font-bold text-on-surface",
    staticOnly ? "Static analysis only" : ml.model?.name ? `${ml.model.name} model score` : "Model review"));
  panel.appendChild(head);

  for (const fn of ml.unscored || []) {
    panel.appendChild(el("p", "font-code-md text-[12px] text-on-surface-variant",
      `Unscored · ${fn.name || "(snippet)"} · lines ${fn.start_line}–${fn.end_line} · ${fn.reason}`));
  }

  if (!ml.available) {
    panel.appendChild(
      el("p", "font-body-md text-[12px] text-on-surface-variant",
        staticOnly ? result.capabilities.limitation : `Not scored: ${ml.reason || "model unavailable"}.`),
    );
    return panel;
  }

  const flagged = ml.flagged_count || 0;
  const comparison = ml.functions?.some(fn => fn.flagged && fn.score === ml.threshold)
    ? "at or above threshold" : "above threshold";
  head.appendChild(
    el("span",
      `px-2 py-0.5 rounded border text-[11px] font-bold ${styleFor(flagged ? "HIGH" : "INFO").badge}`,
      flagged ? `${flagged} function${flagged === 1 ? "" : "s"} ${comparison}` : "below threshold"),
  );
  head.appendChild(
    el("span", "ml-auto font-code-md text-[11px] text-on-surface-variant/70",
      `threshold ${ml.model?.name === "Hybrid R-GCN V2" ? ml.threshold : Number(ml.threshold).toFixed(3)}`),
  );

  const table = el("table", "w-full text-left font-code-md text-[12px]");
  const headRow = el("tr", "text-on-surface-variant/70");
  ["Function", "Range", "Score", "Margin", "Review"].forEach((label) =>
    headRow.appendChild(el("th", "py-1 pr-3 font-medium", label)));
  const thead = el("thead");
  thead.appendChild(headRow);
  table.appendChild(thead);

  const tbody = el("tbody");
  (ml.functions || []).forEach((fn) => {
    const row = el("tr", "border-t border-white/5");
    row.appendChild(el("td", "py-1 pr-3 text-on-surface", fn.name || "(whole snippet)"));
    row.appendChild(el("td", "py-1 pr-3 text-on-surface-variant", `${fn.start_line}–${fn.end_line}`));
    row.appendChild(el("td", "py-1 pr-3 text-on-surface",
      Number(fn.score).toFixed(ml.model?.name === "Hybrid R-GCN V2" ? 6 : 3)));
    const margin = fn.threshold_margin;
    row.appendChild(el("td", "py-1 pr-3 text-on-surface-variant",
      margin == null ? "—" : `${margin >= 0 ? "+" : ""}${Number(margin).toFixed(6)}`));
    row.appendChild(
      el("td", `py-1 ${fn.flagged ? "text-error font-bold" : "text-on-surface-variant/60"}`,
        `${fn.flagged ? "review" : "—"}${fn.truncated ? " · truncated" : ""}`),
    );
    tbody.appendChild(row);
  });
  table.appendChild(tbody);
  const scroller = el("div", "overflow-x-auto");
  scroller.appendChild(table);
  panel.appendChild(scroller);

  if (ml.functions_skipped) {
    panel.appendChild(
      el("p", "font-body-md text-[11px] text-on-surface-variant mt-2",
        `${ml.functions_skipped} function(s) not scored due to limits or missing model inputs.`),
    );
  }

  panel.appendChild(
    el("p", "font-body-md text-[11px] text-on-surface-variant/80 mt-2 leading-relaxed",
      ml.note || "Ranking signal for review, not a verdict. The security score is not affected."),
  );

  return panel;
}

/** Full result view, or an explicit "no findings" state. */
export function renderResult(container, result) {
  clear(container);
  const partial = result.files?.filter(file => file.capabilities?.parse_warning);
  const warning = partial?.length
    ? `Syntax errors in ${partial.length} file(s). Findings and the static score may be incomplete.`
    : result.capabilities?.parse_warning;
  if (warning) container.appendChild(el("p", "text-error mb-3", warning));
  if (!result.files?.length || result.files.some(file => !file.error)) {
    container.appendChild(renderSummary(result));
  }

  const mlPanel = renderMLPanel(result);
  if (mlPanel) container.appendChild(mlPanel);

  // Repository analyses carry a per-file breakdown and an account of what
  // was skipped; show both so a partial scan never looks complete.
  if (Array.isArray(result.files)) {
    if (result.truncated) {
      container.appendChild(
        el("p", "font-body-md text-[12px] text-error mb-3",
          "The archive exceeded the scan limits; not every file was analyzed."),
      );
    }
    const skipped = Object.entries(result.skipped || {});
    if (skipped.length) {
      container.appendChild(
        el("p", "font-code-md text-[11px] text-on-surface-variant mb-3",
          `skipped: ${skipped.map(([reason, n]) => `${reason} ${n}`).join(" · ")}`),
      );
    }
    const mlSummary = result.ml_summary;
    if (mlSummary) {
      container.appendChild(
        el("p", "font-body-md text-[12px] text-on-surface-variant mb-3",
          mlSummary.available
            ? `Model: ${mlSummary.files_scored} C/C++ file(s) scored, ${mlSummary.files_flagged} at or above threshold` +
              (mlSummary.files_skipped_for_time ? `, ${mlSummary.files_skipped_for_time} not scored (time budget)` : "") +
              (mlSummary.files_without_graph ? `, ${mlSummary.files_without_graph} without a usable graph` : "") +
              (mlSummary.functions_limited ? `, ${mlSummary.functions_limited} functions over the limit` : "") +
              ". Model scores do not change the static score."
            : `Model scores: not available (${mlSummary.reason}).`),
      );
    }
    const failed = result.files.filter(file => file.error).length;
    if (failed) {
      container.appendChild(el("p", "text-error mb-3",
        `Incomplete analysis. ${failed} of ${result.files.length} files failed. ` +
        (failed === result.files.length ? "No security score is available." : "The score excludes failed files.")));
    }
    renderFileTable(container, result.files);
    if (failed && failed === result.files.length) return;
    for (const file of result.files) {
      if (!file.ml_prediction) continue;
      const details = el("details", "mb-3");
      details.appendChild(el("summary", "cursor-pointer font-code-md text-[12px] py-2",
        `Function review · ${file.path}`));
      details.addEventListener("toggle", () => {
        if (details.open && details.children.length === 1) details.appendChild(renderMLPanel(file));
      });
      container.appendChild(details);
    }
  }

  const findings = (result.vulnerabilities || [])
    .slice()
    .sort((a, b) => styleFor(a.severity).order - styleFor(b.severity).order);

  if (!findings.length) {
    const wrap = el("div", "flex flex-col items-center justify-center py-12 px-6 text-center gap-2");
    wrap.appendChild(el("p", "font-headline-md text-[16px] font-bold text-on-surface", "No static findings"));
    wrap.appendChild(
      el("p", "font-body-md text-[13px] text-on-surface-variant max-w-md leading-relaxed",
        "The static checks found no matching rules or taint paths. Review any function scores separately. " +
        "These checks cannot establish that the code is secure."),
    );
    container.appendChild(wrap);
    return;
  }

  const heading = el("div", "section-head mt-3");
  heading.appendChild(el("h2", "", "Static findings"));
  const list = el("div", "");
  const levels = [...new Set(findings.map(f => f.severity))];
  if (levels.length > 1) {
    const filter = el("select", "");
    filter.setAttribute("aria-label", "Filter findings by severity");
    filter.add(new Option("All severities", ""));
    levels.forEach(level => filter.add(new Option(level, level)));
    filter.addEventListener("change", () => {
      findings.forEach((f, i) => { list.children[i].hidden = Boolean(filter.value && f.severity !== filter.value); });
    });
    heading.appendChild(filter);
  }
  container.appendChild(heading);
  container.appendChild(el("p", "mb-3", "Confidence is a rule-based estimate. Verify each finding in context."));
  findings.forEach((v, i) => list.appendChild(renderFinding(v, i)));
  container.appendChild(list);
}

/** Local, human-readable timestamp; falls back to the raw value. */
export function formatDate(iso) {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? String(iso || "—") : date.toLocaleString();
}

export function severityBadge(level) {
  const text = String(level || "UNKNOWN").toUpperCase();
  return el("span", `px-2 py-0.5 rounded border text-[11px] font-bold ${styleFor(text).badge}`, text);
}

/**
 * Table of stored analyses.
 *
 * `actions(item)` returns the nodes for the last column, so each page decides
 * what a row can do (open, download, delete) without duplicating the table.
 */
export function renderAnalysisTable(container, items, { actions } = {}) {
  clear(container);

  const wrap = el("div", "overflow-x-auto rounded-xl border border-white/10");
  const table = el("table", "w-full text-left font-body-md text-[13px]");
  const head = el("tr", "bg-white/5 text-on-surface-variant text-[11px] uppercase tracking-wider");
  ["Date", "Target", "Kind", "Language", "Score", "Risk", "Findings", ""].forEach((h) =>
    head.appendChild(el("th", "px-3 py-2 font-medium", h)),
  );
  const thead = el("thead");
  thead.appendChild(head);
  table.appendChild(thead);

  const body = el("tbody");
  items.forEach((item) => {
    const row = el("tr", "border-t border-white/5 hover:bg-white/5");
    row.dataset.analysisId = item.analysis_id;
    row.appendChild(el("td", "px-3 py-2 text-on-surface-variant whitespace-nowrap", formatDate(item.created_at)));
    row.appendChild(el("td", "px-3 py-2 font-code-md text-on-surface", item.filename || "(snippet)"));
    row.appendChild(el("td", "px-3 py-2 text-on-surface-variant", item.kind));
    row.appendChild(el("td", "px-3 py-2 text-on-surface-variant", item.language));
    row.appendChild(el("td", "px-3 py-2 text-on-surface font-bold", item.security_score));
    const risk = el("td", "px-3 py-2");
    risk.appendChild(severityBadge(item.risk_level));
    row.appendChild(risk);
    row.appendChild(el("td", "px-3 py-2 text-on-surface", item.total_findings));
    const cell = el("td", "px-3 py-2 whitespace-nowrap text-right");
    if (actions) actions(item).forEach((node) => cell.appendChild(node));
    row.appendChild(cell);
    body.appendChild(row);
  });
  table.appendChild(body);
  wrap.appendChild(table);
  container.appendChild(wrap);
}

/** Small text button or link used in table action cells. */
export function actionButton(label, iconName, { href, onClick, tone = "neutral" } = {}) {
  const node = el(href ? "a" : "button",
    `inline-flex items-center gap-1 px-2 py-1 ml-1 rounded border text-[11px] transition-colors ${
      tone === "danger"
        ? "border-error/30 text-error hover:bg-error/10"
        : "border-white/15 text-on-surface-variant hover:text-primary-container hover:border-primary-container/40"
    }`);
  if (href) {
    node.href = href;
  } else {
    node.type = "button";
  }
  if (onClick) node.addEventListener("click", onClick);
  const path = actionIcons[iconName];
  if (path) node.appendChild(icon(path));
  node.appendChild(el("span", "", label));
  return node;
}

/** Per-file breakdown for a repository analysis. */
export function renderFileTable(container, files) {
  const wrap = el("div", "overflow-x-auto rounded-xl border border-white/10 mb-4");
  const table = el("table", "w-full text-left font-body-md text-[13px]");
  const head = el("tr", "bg-white/5 text-on-surface-variant text-[11px] uppercase tracking-wider");
  ["File", "Language", "Static score", "Risk", "Findings", "ML max"].forEach((h) =>
    head.appendChild(el("th", "px-3 py-2 font-medium", h)),
  );
  const thead = el("thead");
  thead.appendChild(head);
  table.appendChild(thead);

  const body = el("tbody");
  files.forEach((file) => {
    const row = el("tr", "border-t border-white/5");
    const path = el("td", "px-3 py-2 font-code-md text-on-surface", file.path);
    if (file.capabilities?.parse_warning) path.appendChild(el("p", "text-error", "Partial parse"));
    row.appendChild(path);
    row.appendChild(el("td", "px-3 py-2 text-on-surface-variant", file.language));
    if (file.error) {
      const failed = el("td", "px-3 py-2 text-error", `analysis failed: ${file.error}`);
      failed.colSpan = 4;
      row.appendChild(failed);
    } else {
      row.appendChild(el("td", "px-3 py-2 text-on-surface font-bold", file.security_risk.security_score));
      const risk = el("td", "px-3 py-2");
      risk.appendChild(severityBadge(file.security_risk.risk_level));
      row.appendChild(risk);
      row.appendChild(el("td", "px-3 py-2 text-on-surface", file.total_findings));
      // Model column: max function score, highlighted when above threshold.
      const ml = file.ml_prediction;
      row.appendChild(
        ml?.available
          ? el("td", `px-3 py-2 font-code-md ${ml.flagged ? "text-error font-bold" : "text-on-surface-variant"}`,
            `${Number(ml.max_score).toFixed(3)}${ml.flagged ? " review" : ""}`)
          : el("td", "px-3 py-2 text-on-surface-variant/50",
            file.capabilities?.ml_policy === "static_only" ? "Static only" : ml?.reason || file.ml_reason || "—"),
      );
    }
    body.appendChild(row);
  });
  table.appendChild(body);
  wrap.appendChild(table);
  container.appendChild(wrap);
}

const actionIcons = {
  open_in_new: "M13 4h7v7m0-7L9 15m1-10H4v15h15v-6",
  download: "M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5",
  delete: "M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7",
  data_object: "M9 3Q6 3 6 6v3q0 3-3 3 3 0 3 3v3q0 3 3 3M15 3q3 0 3 3v3q0 3 3 3-3 0-3 3v3q0 3-3 3",
  chevron_left: "M15 5l-7 7 7 7", chevron_right: "M9 5l7 7-7 7",
};

export function statsPending(container, pending) {
  if (!container) return;
  container.setAttribute("aria-busy", String(pending));
  if (pending && !container.firstChild) {
    const grid = el("div", "grid skeleton");
    grid.setAttribute("aria-hidden", "true");
    for (let i = 0; i < 4; i++) grid.appendChild(el("div", "tile"));
    container.appendChild(grid);
    container.appendChild(el("div", "risk-chart skeleton"));
  } else if (!pending && container.querySelector(".skeleton")) {
    clear(container);
  }
}

/** Aggregate tiles for GET /analyses/stats (dashboard and reports). */
function statTile(label, value) {
  const tile = el("div", "tile");
  tile.appendChild(el("p", "font-body-md text-[11px] uppercase tracking-wider text-on-surface-variant mb-1", label));
  tile.appendChild(el("p", "font-headline-md text-[24px] font-bold text-on-surface", value ?? "—"));
  return tile;
}

export function renderStats(container, stats) {
  statsPending(container, false);
  clear(container);
  const grid = el("div", "grid grid-cols-2 md:grid-cols-4 gap-3 mb-4");
  grid.appendChild(statTile("Analyses", stats.total_analyses));
  grid.appendChild(statTile("Findings", stats.total_findings));
  grid.appendChild(statTile("Avg. static score", stats.average_security_score));
  grid.appendChild(statTile("High or critical risk", (stats.by_risk_level?.HIGH || 0) + (stats.by_risk_level?.CRITICAL || 0)));
  container.appendChild(grid);

  const risks = Object.entries(stats.by_risk_level || {}).sort(([a], [b]) => styleFor(a).order - styleFor(b).order);
  if (risks.length) {
    const chart = el("section", "risk-chart");
    chart.appendChild(el("h2", "", "Analyses by static risk"));
    const track = el("div", "risk-track");
    track.setAttribute("aria-hidden", "true");
    const row = el("div", "legend");
    risks.forEach(([level, count]) => {
      const color = styleFor(level).color;
      const segment = el("span", color);
      segment.style.flex = String(count);
      track.appendChild(segment);
      row.appendChild(el("span", color, `${level} · ${count}`));
    });
    chart.append(track, row);
    container.appendChild(chart);
  }
  const languages = Object.entries(stats.by_language || {});
  if (languages.length) container.appendChild(el("p", "mt-2",
    "Analyses by language group · " + languages.map(([lang, n]) => `${lang} (${n})`).join(" · ")));
}
