"""The ML section in the Markdown report and in the results page renderer."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from app.services.report_service import render_markdown

ROOT = Path(__file__).resolve().parents[2]
RENDER_JS = ROOT / "frontend" / "assets" / "js" / "render.js"

BASE = {
    "analysis_id": "abc",
    "language": "c",
    "security_risk": {"security_score": 80, "risk_level": "LOW", "severity_counts": {}},
    "vulnerability_summary": {"total": 0},
    "vulnerabilities": [],
}

AVAILABLE = {
    "available": True,
    "threshold": 0.12,
    "flagged_count": 1,
    "functions": [
        {"name": "copy", "start_line": 7, "end_line": 10, "score": 0.81, "flagged": True},
        {"name": None, "start_line": 1, "end_line": 2, "score": 0.01, "flagged": False},
    ],
    "functions_skipped": 0,
}


# ----------------------------------------------------------------------
# Markdown report
# ----------------------------------------------------------------------


def test_report_lists_each_scored_function():
    text = render_markdown({**BASE, "ml_prediction": AVAILABLE})

    assert "## CodeBERT model score" in text
    assert "Threshold 0.1200" in text
    assert "| copy | 7–10 | 0.810 | yes |" in text
    assert "| (whole snippet) | 1–2 | 0.010 | no |" in text
    assert "does not affect the security score" in text


def test_report_states_why_ml_was_not_scored():
    text = render_markdown(
        {**BASE, "ml_prediction": {"available": False, "reason": "checkpoint missing"}}
    )

    assert "Not scored: checkpoint missing." in text


def test_report_without_ml_section_is_unchanged():
    assert "CodeBERT" not in render_markdown(BASE)


def test_report_escapes_function_names():
    ml = {**AVAILABLE, "functions": [{**AVAILABLE["functions"][0], "name": "a|b"}]}

    assert "| a\\|b |" in render_markdown({**BASE, "ml_prediction": ml})


# ----------------------------------------------------------------------
# Frontend renderer, executed in Node against a minimal DOM
# ----------------------------------------------------------------------

# Just enough DOM for render.js: elements with children, attributes, classes
# and textContent. There is deliberately no innerHTML, so any use of it by the
# renderer fails the test instead of passing silently.
NODE_HARNESS = r"""
class Node {
  constructor(tag) { this.tag = tag; this.children = []; this.attrs = {}; this._text = "";
    this.className = ""; this.classList = { add: (c) => { this.className += " " + c; } }; }
  appendChild(c) { this.children.push(c); return c; }
  removeChild(c) { this.children = this.children.filter((x) => x !== c); }
  get firstChild() { return this.children[0] || null; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  set textContent(v) { this._text = v; this.children = []; }
  get textContent() { return this._text + this.children.map((c) => c.textContent).join(""); }
}
globalThis.document = { createElement: (t) => new Node(t) };
const { renderMLPanel } = await import(process.argv[2]);
const results = JSON.parse(process.argv[3]).map((r) => {
  const p = renderMLPanel(r);
  if (!p) return null;
  const tags = []; (function walk(n) { tags.push(n.tag); n.children.forEach(walk); })(p);
  return { state: p.attrs["data-cs-ml"], text: p.textContent, tags };
});
console.log(JSON.stringify(results));
"""


def _render(*results):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")

    harness = Path(__file__).with_name("_ml_render_harness.mjs")
    harness.write_text(NODE_HARNESS, encoding="utf-8")
    try:
        completed = subprocess.run(
            [node, str(harness), RENDER_JS.as_uri(), json.dumps(list(results))],
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        harness.unlink(missing_ok=True)

    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def test_hybrid_policy_equality_and_exact_threshold():
    threshold = 0.642432451248169
    prediction = {
        **AVAILABLE, "model": {"name": "Hybrid R-GCN V2"}, "threshold": threshold,
        "functions": [{**AVAILABLE["functions"][0], "score": threshold, "threshold_margin": 0}],
    }
    result = {**BASE, "ml_prediction": prediction}
    (panel,) = _render(result)
    assert str(threshold) in panel["text"] and "1 function at or above threshold" in panel["text"]
    assert str(threshold) in render_markdown(result)


def test_panel_shows_scores_threshold_and_review_flag():
    (panel,) = _render({**BASE, "ml_prediction": AVAILABLE})

    assert panel["state"] == "available"
    assert "threshold 0.120" in panel["text"]
    assert "1 function above threshold" in panel["text"]
    assert "copy" in panel["text"] and "0.810" in panel["text"]
    assert "(whole snippet)" in panel["text"]
    assert "review" in panel["text"]
    assert "table" in panel["tags"]


def test_panel_explains_unavailable_model_and_absent_section():
    unavailable, absent = _render(
        {**BASE, "ml_prediction": {"available": False, "reason": "trained on C/C++ only"}},
        BASE,
    )

    assert unavailable["state"] == "unavailable"
    assert "Not scored: trained on C/C++ only." in unavailable["text"]
    assert "table" not in unavailable["tags"]
    assert absent is None


def test_static_only_analysis_explains_policy_in_ui_and_report():
    result = {
        **BASE,
        "language": "python",
        "capabilities": {"ml_policy": "static_only", "limitation": "No validated Python model."},
        "ml_prediction": {"available": False, "reason": "C/C++ only"},
    }
    (panel,) = _render(result)
    assert "Static analysis only" in panel["text"]
    assert "No validated Python model." in panel["text"]
    assert "## Static analysis only" in render_markdown(result)
    assert "CodeBERT model score" not in render_markdown(result)


def test_panel_explains_function_range_margin_and_unscored_functions():
    ml = {
        **AVAILABLE,
        "model": {"name": "Hybrid R-GCN V2"},
        "functions": [{**AVAILABLE["functions"][0], "truncated": True, "threshold_margin": 0.69}],
        "unscored": [{"name": "other", "start_line": 12, "end_line": 16, "reason": "parse_failure"}],
    }
    (panel,) = _render({**BASE, "ml_prediction": ml})
    for value in ("Hybrid R-GCN V2", "Range", "+0.690000", "truncated", "other", "parse_failure"):
        assert value in panel["text"]


def test_panel_renders_hostile_function_names_as_text():
    hostile = '<img src=x onerror="alert(1)">'
    ml = {**AVAILABLE, "functions": [{**AVAILABLE["functions"][0], "name": hostile}]}

    (panel,) = _render({**BASE, "ml_prediction": ml})

    assert hostile in panel["text"]
    assert "img" not in panel["tags"]
