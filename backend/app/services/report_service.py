"""
Render a stored analysis as a human-readable Markdown report.

Only data present in the stored analysis is written. Nothing is inferred or
embellished: if a finding has no CWE, the report says so instead of guessing.
"""

from __future__ import annotations

from typing import Any

SEVERITY_ORDER = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}


def _cell(value: Any) -> str:
    """Escape a value for a Markdown table cell."""

    if value is None or value == "":
        return "—"
    text = str(value).replace("\r", " ").replace("\n", " ")
    return text.replace("|", "\\|").replace("`", "'")


def _sorted_findings(findings: list[dict]) -> list[dict]:
    return sorted(
        findings,
        key=lambda f: (
            SEVERITY_ORDER.get(str(f.get("severity", "")).upper(), 9),
            str(f.get("file") or ""),
            f.get("line") or 0,
        ),
    )


def _model_review(entry, heading="##"):
    ml = entry["ml_prediction"]
    if (entry.get("capabilities") or {}).get("ml_policy") == "static_only":
        return [f"{heading} Static analysis only", "", _cell(ml.get("reason")), ""]
    name = (ml.get("model") or {}).get("name", "CodeBERT")
    lines = [f"{heading} {_cell(name)} model score", ""]
    if not ml.get("available"):
        lines += [f"Not scored: {_cell(ml.get('reason'))}.", ""]
    else:
        threshold = ml["threshold"]
        display = str(threshold) if name == "Hybrid R-GCN V2" else f"{threshold:.4f}"
        lines += [
            f"Threshold {display} (selected on the validation split). "
            f"{ml.get('flagged_count', 0)} of {len(ml.get('functions') or [])} functions at or above it.",
            "",
            "| Function | Function range | Score | Review | Margin | Truncated |",
            "|---|---|---|---|---|---|",
        ]
        for fn in ml.get("functions") or []:
            margin = fn.get("threshold_margin")
            distance = f"{margin:+.6f}" if margin is not None else "—"
            score = f"{fn['score']:.6f}" if name == "Hybrid R-GCN V2" else f"{fn['score']:.3f}"
            lines.append(
                f"| {_cell(fn.get('name') or '(whole snippet)')} | {fn.get('start_line')}–{fn.get('end_line')} "
                f"| {score} | {'yes' if fn.get('flagged') else 'no'} | {distance} "
                f"| {'yes' if fn.get('truncated') else 'no'} |"
            )
        lines += ["", ml.get("note") or "The model score does not affect the security score above.", ""]
    for fn in ml.get("unscored", []):
        lines += [f"Unscored {_cell(fn.get('name') or '(snippet)')} at lines "
                  f"{fn['start_line']}–{fn['end_line']} ({_cell(fn['reason'])}).", ""]
    if ml.get("functions_limited"):
        lines += [f"{ml['functions_limited']} more functions exceeded the scoring limit.", ""]
    return lines


def render_markdown(analysis: dict[str, Any]) -> str:
    risk = analysis.get("security_risk") or {}
    summary = analysis.get("vulnerability_summary") or {}
    counts = risk.get("severity_counts") or {}
    findings = _sorted_findings(analysis.get("vulnerabilities") or [])
    is_repo = analysis.get("kind") == "repository"
    files = analysis.get("files") or []
    failed = [entry for entry in files if entry.get("error")] if is_repo else []
    if failed and len(failed) == len(files):
        risk = {}

    lines = [
        "# CodeSentinel-AI Security Report",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Analysis ID | `{_cell(analysis.get('analysis_id'))}` |",
        f"| Created | {_cell(analysis.get('created_at'))} |",
        f"| Target | {_cell(analysis.get('filename'))} |",
        f"| Language | {_cell(', '.join(analysis.get('languages') or []) or analysis.get('language'))} |",
        f"| Security score | **{_cell(risk.get('security_score'))} / 100** |",
        f"| Risk level | **{_cell(risk.get('risk_level'))}** |",
        f"| Total findings | {_cell(summary.get('total', len(findings)))} |",
    ]

    if is_repo:
        analyzed = summary.get("files_analyzed")
        if failed:
            analyzed = len(analysis["files"]) - len(failed)
        lines += [
            f"| Files analyzed | {_cell(analyzed)} |",
            f"| Files failed | {len(failed)} |",
            f"| Files with findings | {_cell(summary.get('files_with_findings'))} |",
            f"| Average file score | {_cell(analysis.get('average_file_score'))} |",
            f"| Truncated by limits | {'yes' if analysis.get('truncated') else 'no'} |",
        ]

        if failed:
            lines += ["", "## Incomplete analysis", "", "Failed files are excluded from the static score.", ""]
            lines.extend(f"- {_cell(entry['path'])} — {_cell(entry['error'])}" for entry in failed)
            if not analyzed:
                return "\n".join(lines + ["", "No files were successfully analyzed. No score is available."])

    for entry in files if is_repo else [analysis]:
        warning = (entry.get("capabilities") or {}).get("parse_warning")
        if warning:
            target = _cell(entry["path"]) + " — " if is_repo else ""
            lines += ["", f"**Partial analysis** {target}{warning}"]

    lines += ["", "## Severity breakdown", "", "| Severity | Count |", "|---|---|"]
    for severity in SEVERITY_ORDER:
        lines.append(f"| {severity} | {counts.get(severity, 0)} |")

    lines += ["", "## Findings from static analysis", ""]

    if not findings:
        lines.append(
            "No findings were reported by the rule-based and taint analyzers. "
            "This is not proof that the code is free of vulnerabilities."
        )
    else:
        header = "| # | Severity | Type | CWE | Location | Confidence | Title |"
        lines += [header, "|---|---|---|---|---|---|---|"]
        for index, finding in enumerate(findings, start=1):
            location = f"line {finding['line']}" if finding.get("line") else "—"
            if finding.get("file"):
                location = f"{finding['file']}:{finding.get('line') or '?'}"
            confidence = finding.get("confidence")
            lines.append(
                "| {i} | {sev} | {typ} | {cwe} | {loc} | {conf} | {title} |".format(
                    i=index,
                    sev=_cell(finding.get("severity")),
                    typ=_cell(finding.get("type")),
                    cwe=_cell(finding.get("cwe")),
                    loc=_cell(location),
                    conf=f"{confidence:.2f}" if isinstance(confidence, (int, float)) else "—",
                    title=_cell(finding.get("title")),
                )
            )

        lines += ["", "## Details", ""]
        for index, finding in enumerate(findings, start=1):
            lines.append(f"### {index}. {_cell(finding.get('title') or finding.get('type'))}")
            lines.append("")
            if finding.get("description"):
                lines.append(_cell(finding["description"]))
                lines.append("")
            if finding.get("code"):
                code = str(finding["code"]).replace("```", "'''")
                lines += ["```", code, "```", ""]
            if finding.get("recommendation"):
                lines.append(f"**Recommendation:** {_cell(finding['recommendation'])}")
                lines.append("")

    if analysis.get("ml_prediction"):
        lines.extend(_model_review(analysis))
    if is_repo:
        for entry in analysis.get("files", []):
            if entry.get("ml_prediction"):
                lines += [f"### {_cell(entry.get('path'))}", ""]
                lines.extend(_model_review(entry, "####"))
            elif entry.get("ml_reason"):
                lines += [f"{_cell(entry['path'])} was unscored. {_cell(entry['ml_reason'])}", ""]

    if is_repo and analysis.get("skipped"):
        lines += ["## Skipped archive members", "", "| Reason | Count |", "|---|---|"]
        for reason, count in sorted(analysis["skipped"].items()):
            lines.append(f"| {_cell(reason)} | {count} |")
        lines.append("")

    lines += [
        "---",
        "",
        "Generated by CodeSentinel-AI static analysis (rule-based + taint). "
        "Confidence values are heuristic and not calibrated probabilities.",
        "",
    ]
    return "\n".join(lines)
