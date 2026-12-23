"""The `codesentinel` command-line scanner (app/cli.py)."""

import json
import zipfile

import pytest

from app.cli import main

VULN_C = "void f(char *s) {\n  char b[8];\n  strcpy(b, s);\n}\n"
VULN_PHP = "<?php\nsystem($_GET['c']);\n"
CLEAN_PY = "def add(a, b):\n    return a + b\n"


@pytest.fixture
def project(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    (root / "src").mkdir(parents=True)
    (root / "src" / "a.c").write_text(VULN_C)
    (root / "src" / "b.php").write_text(VULN_PHP)
    (root / "src" / "ok.py").write_text(CLEAN_PY)
    (root / "node_modules").mkdir()
    (root / "node_modules" / "lib.js").write_text("eval(x)\n")
    (root / "notes.txt").write_text("not code")
    monkeypatch.chdir(root)
    return root


def run(capsys, *argv):
    code = main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_failed_analysis_never_passes_as_clean(project, capsys, monkeypatch):
    def fail(**kwargs):
        raise ValueError("fixture failure")

    monkeypatch.setattr("app.services.analyzer.analyze_code", fail)
    code, out, _ = run(capsys, "scan", "src/a.c", "--format", "sarif")
    assert code == 2
    invocation = json.loads(out)["runs"][0]["invocations"][0]
    assert not invocation["executionSuccessful"]
    assert "a.c" in invocation["toolExecutionNotifications"][0]["message"]["text"]


def test_text_report_lists_findings_and_summary(project, capsys):
    code, out, _ = run(capsys, "scan", ".")

    assert code == 0
    assert "src/a.c:3" in out and "CWE-120" in out
    assert "src/b.php:2" in out and "CWE-78" in out
    assert "3 file(s) scanned" in out
    assert "node_modules" not in out  # vendored code is skipped


@pytest.mark.parametrize("level, expected", [("HIGH", 1), ("CRITICAL", 1)])
def test_fail_on_sets_exit_code(project, capsys, level, expected):
    assert run(capsys, "scan", ".", "--fail-on", level)[0] == expected


def test_fail_on_passes_when_nothing_reaches_the_level(project, capsys):
    assert run(capsys, "scan", "src/ok.py", "--fail-on", "low")[0] == 0


def test_min_severity_filters_output_but_not_the_gate(project, capsys):
    code, out, _ = run(capsys, "scan", ".", "--min-severity", "critical", "--fail-on", "high")

    assert "CWE-120" not in out           # the HIGH strcpy finding is hidden...
    assert code == 1                      # ...but still fails the gate


def test_json_output(project, capsys):
    code, out, _ = run(capsys, "scan", ".", "--format", "json")

    data = json.loads(out)
    assert code == 0
    assert {f["path"] for f in data["files"]} == {"src/a.c", "src/b.php", "src/ok.py"}
    assert {f["cwe"] for f in data["findings"]} >= {"CWE-120", "CWE-78"}


def test_sarif_output_is_valid_2_1_0(project, capsys):
    _, out, _ = run(capsys, "scan", ".", "--format", "sarif")

    sarif = json.loads(out)
    assert sarif["version"] == "2.1.0"
    run_ = sarif["runs"][0]
    driver = run_["tool"]["driver"]
    assert driver["name"] == "CodeSentinel-AI"
    rule_ids = {r["id"] for r in driver["rules"]}
    for result in run_["results"]:
        assert result["ruleId"] in rule_ids
        assert result["level"] in {"error", "warning", "note"}
        location = result["locations"][0]["physicalLocation"]
        assert location["artifactLocation"]["uri"].startswith("src/")
        assert location["region"]["startLine"] >= 1
    for rule in driver["rules"]:
        assert 0 < float(rule["properties"]["security-severity"]) <= 10


def test_markdown_output_to_file(project, capsys):
    target = project / "report.md"
    code, out, _ = run(capsys, "scan", "src", "--format", "markdown", "-o", str(target))

    assert code == 0 and out == ""
    text = target.read_text(encoding="utf-8")
    assert text.startswith("# CodeSentinel-AI Security Report")
    assert "CWE-78" in text


def test_zip_archive_is_scanned_without_extracting(project, capsys):
    archive = project / "repo.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("app/a.c", VULN_C)
        z.writestr("../evil.c", VULN_C)
        z.writestr("vendor/x.php", VULN_PHP)

    code, out, _ = run(capsys, "scan", "repo.zip", "--format", "json")

    data = json.loads(out)
    assert code == 0
    assert [f["path"] for f in data["files"]] == ["repo.zip/app/a.c"]
    assert data["skipped"] == {"unsafe_path": 1, "vendored_directory": 1}


def test_language_override(project, capsys):
    (project / "script").write_text(VULN_PHP)

    code, out, _ = run(capsys, "scan", "script", "--language", "php", "--format", "json")

    assert code == 0
    assert json.loads(out)["files"][0]["language"] == "php"


def test_usage_errors_exit_2(project, capsys):
    assert run(capsys, "scan", "missing.c")[0] == 2
    assert run(capsys, "scan", "notes.txt")[0] == 2           # nothing analyzable
    assert run(capsys, "scan", ".", "--language", "cobol")[0] == 2


def test_languages_command_lists_all(capsys):
    from app.language_registry import LANGUAGES

    code, out, _ = run(capsys, "languages")

    assert code == 0
    assert len(out.strip().splitlines()) == len(LANGUAGES)


def test_scan_never_writes_the_analysis_database(project, capsys):
    from pathlib import Path

    from app.config import settings

    run(capsys, "scan", ".")

    assert not Path(settings.database_path).exists()


def test_exclude_skips_matching_paths(project, capsys):
    code, out, _ = run(capsys, "scan", ".", "--exclude", "src/*.php", "--format", "json")

    data = json.loads(out)
    assert "src/b.php" not in {f["path"] for f in data["files"]}
    assert data["skipped"]["excluded"] == 1


def test_inline_comment_suppresses_a_reviewed_line(project, capsys):
    (project / "src" / "a.c").write_text(
        "void f(char *s) {\n  char b[8];\n  strcpy(b, s); /* codesentinel: ignore - length checked by caller */\n}\n"
    )

    code, out, _ = run(capsys, "scan", "src/a.c", "--fail-on", "high", "--format", "json")

    data = json.loads(out)
    assert code == 0
    assert data["findings"] == []
    assert data["suppressed"] == 1
    assert data["files"][0]["security_risk"]["security_score"] == 100


def test_suppression_requires_comment_and_secret_is_redacted(project, capsys):
    (project / "src/a.c").write_text(
        'void f(char *x) { char b[8]; const char *password = "private-example"; '
        'strcpy(b, x); puts("codesentinel: ignore"); }\n'
    )
    _, out, _ = run(capsys, "scan", "src/a.c", "--format", "json")
    assert "private-example" not in out
    data = json.loads(out)
    assert data["suppressed"] == 0
    assert {"CWE-120", "CWE-798"} <= {f["cwe"] for f in data["findings"]}


def test_multiline_comments_preserve_real_finding_location(project, capsys):
    (project / "src/a.c").write_text(
        "/* strcpy(a, b);\nstrcpy(c, d); */\nvoid f(char *x) { char b[8]; strcpy(b, x); }\n"
    )
    _, out, _ = run(capsys, "scan", "src/a.c", "--format", "json")
    assert [f["line"] for f in json.loads(out)["findings"]] == [3]


def test_suppression_is_reported_in_text_output(project, capsys):
    (project / "src" / "a.c").write_text("void f(char *s) { char b[8]; strcpy(b, s); } // codesentinel: ignore\n")

    _, out, _ = run(capsys, "scan", "src/a.c")

    assert "suppressed by `codesentinel: ignore` comments: 1" in out
