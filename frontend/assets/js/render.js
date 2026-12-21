/**
 * Rendering helpers for analysis results.
 *
 * Every value that originates from source code or from the backend is written
 * with `textContent`, never `innerHTML`. Analyzed code is attacker-controlled
 * by definition - a tool that renders `<img onerror=...>` from the snippet it
 * is analyzing would be self-XSSing its own operator. The only HTML this file
 * creates is elements it constructs itself.
 */

const SEVERITY_STYLE = {
  CRITICAL: { badge: "bg-error/20 text-error border-error/40", order: 0 },
  HIGH: { badge: "bg-error/15 text-error/90 border-error/30", order: 1 },
  MEDIUM: { badge: "bg-[#ffb59a]/15 text-[#ffb59a] border-[#ffb59a]/30", order: 2 },
  LOW: { badge: "bg-primary-container/15 text-primary-container border-primary-container/30", order: 3 },
  INFO: { badge: "bg-white/10 text-on-surface-variant border-white/20", order: 4 },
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

  const wrap = el("div", "flex flex-col items-center justify-center py-16 px-6 text-center gap-3");

  if (icon) {
    const i = el("span", `material-symbols-outlined text-[40px] ${toneClass}`, icon);
    if (icon === "progress_activity") i.classList.add("animate-spin");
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

/** Summary strip: score, risk level, severity counts. */
function renderSummary(result) {
  const risk = result.security_risk || {};
  const counts = risk.severity_counts || {};

  const bar = el("div", "flex flex-wrap items-center gap-3 p-4 rounded-xl bg-white/5 border border-white/10 mb-4");

  const score = el("div", "flex items-baseline gap-2");
  score.appendChild(el("span", "font-headline-md text-[28px] font-bold text-on-surface", risk.security_score ?? "—"));
  score.appendChild(el("span", "font-body-md text-[12px] text-on-surface-variant", "/ 100 security score"));
  bar.appendChild(score);

  const level = String(risk.risk_level || "UNKNOWN").toUpperCase();
  bar.appendChild(
    el("span", `px-3 py-1 rounded-full border text-[12px] font-bold ${styleFor(level).badge}`, level),
  );

  const total = (result.vulnerabilities || []).length;
  bar.appendChild(
    el("span", "font-body-md text-[13px] text-on-surface-variant",
      `${total} finding${total === 1 ? "" : "s"}`),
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
  meta.textContent = `${result.language || "?"} · id ${String(result.analysis_id || "").slice(0, 8)}`;
  bar.appendChild(meta);

  return bar;
}

/** One finding card. */
function renderFinding(vulnerability, index) {
  const severity = String(vulnerability.severity || "INFO").toUpperCase();
  const card = el("div", "rounded-xl bg-white/5 border border-white/10 p-4 mb-3");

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
        `confidence ${vulnerability.confidence.toFixed(2)}`),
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
    rec.appendChild(el("span", "material-symbols-outlined text-[16px] text-primary-container shrink-0", "lightbulb"));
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
  head.appendChild(el("span", "material-symbols-outlined text-[18px] text-primary-container", "psychology"));
  const staticOnly = result.capabilities?.ml_policy === "static_only";
  head.appendChild(el("span", "font-headline-md text-[14px] font-bold text-on-surface",
    staticOnly ? "Static analysis only" : `${ml.model?.name || "CodeBERT"} model score`));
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
  head.appendChild(
    el("span",
      `px-2 py-0.5 rounded border text-[11px] font-bold ${styleFor(flagged ? "HIGH" : "INFO").badge}`,
      flagged ? `${flagged} function${flagged === 1 ? "" : "s"} above threshold` : "below threshold"),
  );
  head.appendChild(
    el("span", "ml-auto font-code-md text-[11px] text-on-surface-variant/70",
      `threshold ${Number(ml.threshold).toFixed(3)}`),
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
    row.appendChild(el("td", "py-1 pr-3 text-on-surface", Number(fn.score).toFixed(3)));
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
  container.appendChild(renderSummary(result));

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
            ? `Model: ${mlSummary.files_scored} C/C++ file(s) scored, ${mlSummary.files_flagged} above threshold` +
              (mlSummary.files_skipped_for_time ? `, ${mlSummary.files_skipped_for_time} not scored (time budget)` : "") +
              ". Advisory only; the security score is from the rules."
            : `Model scores: not available (${mlSummary.reason}).`),
      );
    }
    renderFileTable(container, result.files);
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
    wrap.appendChild(el("span", "material-symbols-outlined text-[40px] text-primary-container", "verified"));
    wrap.appendChild(el("p", "font-headline-md text-[16px] font-bold text-on-surface", "No static findings"));
    wrap.appendChild(
      el("p", "font-body-md text-[13px] text-on-surface-variant max-w-md leading-relaxed",
        "The static checks found no matching rules or taint paths. Review any function scores separately. " +
        "These checks cannot establish that the code is secure."),
    );
    container.appendChild(wrap);
    return;
  }

  container.appendChild(el("h3", "font-headline-md font-bold my-3", "Static findings"));
  findings.forEach((v, i) => container.appendChild(renderFinding(v, i)));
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
export function actionButton(label, icon, { href, onClick, tone = "neutral" } = {}) {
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
  node.appendChild(el("span", "material-symbols-outlined text-[14px]", icon));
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
    row.appendChild(el("td", "px-3 py-2 font-code-md text-on-surface", file.path));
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

/** Aggregate tiles for GET /analyses/stats (dashboard and reports). */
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
