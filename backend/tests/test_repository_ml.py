"""Model scores in repository (ZIP) scans: per-file results, summary, time budget."""

import io
import zipfile

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.services import ml_service
from app.services.ml_service import LoadedModel, MLScorer
from app.services.report_service import render_markdown

pytestmark = pytest.mark.usefixtures("local_scan_doubles")
client = TestClient(app)

C_FILE = "void f(char *s) { char b[8]; strcpy(b, s); }\nint g(int a) { return a; }\n"


def _zip(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return {"file": ("repo.zip", buffer.getvalue(), "application/zip")}


def _fake(score, calls=None, languages=("c", "cpp")):
    def predict(sources):
        if calls is not None:
            calls.append(len(sources))
        return [score] * len(sources)

    return MLScorer(lambda: LoadedModel(predict, 0.5, None, {"model": "fake", "supported_languages": languages}))


def test_c_files_get_model_scores_and_a_summary():
    ml_service.set_scorer(_fake(0.9))

    body = client.post("/analyze/repository", files=_zip({
        "src/a.c": C_FILE, "src/b.cpp": C_FILE, "tool.py": "print(1)\n",
    })).json()

    summary = body["ml_summary"]
    assert summary["available"] is True
    assert (summary["files_scored"], summary["files_flagged"]) == (2, 2)
    by_path = {f["path"]: f for f in body["files"]}
    assert by_path["src/a.c"]["ml_prediction"]["flagged"] is True
    assert by_path["tool.py"]["ml_prediction"] is None  # model is C/C++ only


def test_model_never_changes_the_rule_based_risk():
    results = []
    for score in (0.0, 1.0):
        ml_service.set_scorer(_fake(score))
        results.append(client.post("/analyze/repository", files=_zip({"a.c": C_FILE})).json())

    assert results[0]["security_risk"] == results[1]["security_risk"]
    assert results[0]["ml_summary"]["files_flagged"] == 0
    assert results[1]["ml_summary"]["files_flagged"] == 1


def test_time_budget_skips_remaining_files(monkeypatch):
    calls = []
    ml_service.set_scorer(_fake(0.1, calls))
    monkeypatch.setattr(settings, "ml_repository_seconds", 0.0)

    body = client.post("/analyze/repository", files=_zip({"a.c": C_FILE, "b.c": C_FILE})).json()

    assert calls == []
    assert body["ml_summary"]["files_skipped_for_time"] == 2
    assert "budget" in body["ml_summary"]["reason"]
    assert body["ml_summary"]["files_scored"] == 0


def test_unavailable_model_is_reported_once_and_not_retried():
    attempts = []

    def loader():
        attempts.append(1)
        raise ml_service.ModelUnavailable("checkpoint missing")

    ml_service.set_scorer(MLScorer(loader))

    body = client.post("/analyze/repository", files=_zip({"a.c": C_FILE, "b.c": C_FILE, "c.c": C_FILE})).json()

    assert body["ml_summary"]["available"] is False
    assert body["ml_summary"]["reason"] == "checkpoint missing"
    assert len(attempts) == 1
    assert all(f["ml_prediction"] is None for f in body["files"])


def test_incompatible_file_does_not_block_later_supported_language():
    ml_service.set_scorer(_fake(0.9, languages=["cpp"]))
    body = client.post("/analyze/repository", files=_zip({"a.c": C_FILE, "b.cpp": C_FILE})).json()
    assert body["ml_summary"]["files_scored"] == 1
    assert body["files"][0]["ml_prediction"] is None
    assert body["files"][1]["ml_prediction"]["available"]


def test_archive_without_compatible_files_says_so():
    ml_service.set_scorer(_fake(0.9))
    body = client.post("/analyze/repository", files=_zip({"app.py": "eval(input())\n"})).json()

    assert body["ml_summary"]["available"] is False
    assert "no compatible" in body["ml_summary"]["reason"]


def test_per_file_failures_do_not_leak_internals(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("C:/secret/path")

    monkeypatch.setattr("app.api.analyze_repository.analyze_code", boom)
    monkeypatch.setattr(settings, "debug", False)

    body = client.post("/analyze/repository", files=_zip({"a.c": C_FILE})).json()

    assert body["files"][0]["error"] == "analysis failed (see server log)"
    assert body["security_risk"] is None and not body["stored"]
    assert body["vulnerability_summary"]["files_analyzed"] == 0
    assert "No score is available" in render_markdown(body)


def test_partial_failure_only_scores_successful_files(monkeypatch):
    from app.services.analyzer import analyze_code

    def partial(code, language):
        if language == "python":
            raise RuntimeError("private failure details")
        return analyze_code(code, language)

    monkeypatch.setattr("app.api.analyze_repository.analyze_code", partial)
    monkeypatch.setattr(settings, "debug", False)
    body = client.post("/analyze/repository", files=_zip({"bad.py": "x = 1", "ok.c": C_FILE})).json()
    assert body["stored"]
    summary = body["vulnerability_summary"]
    assert summary["files_failed"] == summary["files_analyzed"] == 1
    assert body["average_file_score"] == body["security_risk"]["security_score"]
    report = render_markdown(body)
    assert "Incomplete analysis" in report and "bad.py" in report
    assert "private failure details" not in report
