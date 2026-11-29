"""Tests for the Markdown/JSON report endpoint and renderer."""

import io
import json
import zipfile

from fastapi.testclient import TestClient

from app.main import app
from app.services.report_service import render_markdown

client = TestClient(app)

VULN_C = "void f(char *s) {\n    char b[8];\n    strcpy(b, s);\n}\n"


def _stored(code=VULN_C, language="c"):
    return client.post("/analyze", json={"code": code, "language": language, "filename": "a.c"}).json()


def test_markdown_report_contains_the_real_findings():
    data = _stored()

    response = client.get(f"/analysis/{data['analysis_id']}/report")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    assert "attachment" in response.headers["content-disposition"]

    text = response.text
    assert "# CodeSentinel-AI Security Report" in text
    assert data["analysis_id"] in text
    assert f"**{data['security_risk']['security_score']} / 100**" in text
    for finding in data["vulnerabilities"]:
        assert finding["title"] in text
    assert "strcpy(b, s);" in text


def test_json_report_equals_stored_document():
    data = _stored()
    response = client.get(f"/analysis/{data['analysis_id']}/report", params={"format": "json"})

    assert response.status_code == 200
    assert json.loads(response.text) == client.get(f"/analysis/{data['analysis_id']}").json()


def test_report_for_clean_code_does_not_claim_safety():
    data = _stored(code="def f(a):\n    return a\n", language="python")
    text = client.get(f"/analysis/{data['analysis_id']}/report").text
    assert "not proof that the code is free of vulnerabilities" in text


def test_report_unknown_id_and_bad_format():
    assert client.get("/analysis/nope/report").status_code == 404
    data = _stored()
    assert client.get(f"/analysis/{data['analysis_id']}/report", params={"format": "pdf"}).status_code == 422


def test_repository_report_lists_files_and_skips():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("src/a.c", VULN_C)
        archive.writestr("README.md", "hi")
    data = client.post(
        "/analyze/repository", files={"file": ("r.zip", buffer.getvalue(), "application/zip")}
    ).json()

    text = client.get(f"/analysis/{data['analysis_id']}/report").text

    assert "Files analyzed | 1" in text
    assert "src/a.c:3" in text
    assert "unsupported_extension | 1" in text


def test_table_cells_are_escaped():
    analysis = {
        "analysis_id": "x",
        "security_risk": {"security_score": 50, "risk_level": "HIGH", "severity_counts": {}},
        "vulnerability_summary": {"total": 1},
        "vulnerabilities": [
            {"severity": "HIGH", "type": "T", "title": "a | b\nc", "line": 1,
             "code": "x = '```'", "confidence": 0.5}
        ],
    }
    text = render_markdown(analysis)
    assert "a \\| b c" in text
    # A code fence inside the snippet must not terminate the report's fence.
    assert text.count("```") == 2


def test_findings_are_ordered_by_severity():
    analysis = {
        "analysis_id": "x",
        "security_risk": {},
        "vulnerability_summary": {},
        "vulnerabilities": [
            {"severity": "LOW", "title": "low-one"},
            {"severity": "CRITICAL", "title": "crit-one"},
            {"severity": "MEDIUM", "title": "med-one"},
        ],
    }
    text = render_markdown(analysis)
    assert text.index("crit-one") < text.index("med-one") < text.index("low-one")
