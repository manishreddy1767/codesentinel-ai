"""ML scoring in the analysis API (app/services/ml_service.py).

No test here loads the real CodeBERT checkpoint: the root conftest points the
scorer at missing paths, and tests that need a model install a fake one. The
real end-to-end path is covered by an opt-in test at the bottom
(CODESENTINEL_ML_E2E=1) because it needs the trained checkpoint and ~30 s of CPU.
"""

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app
from app.services import ml_service
from app.services.ml_service import (
    LoadedModel,
    MLScorer,
    ModelUnavailable,
    extract_functions,
    score_code,
)

client = TestClient(app)

TWO_FUNCTIONS_C = (
    "#include <string.h>\n"
    "\n"
    "int add(int a, int b) {\n"
    "    return a + b;\n"
    "}\n"
    "\n"
    "void copy(char *s) {\n"
    "    char b[8];\n"
    "    strcpy(b, s);\n"
    "}\n"
)


def _fake(scores, threshold=0.5, calibrate=None, calls=None):
    """A scorer whose model returns `scores` (cycled) for any input."""

    def predict(sources):
        if calls is not None:
            calls.append(list(sources))
        return [scores[i % len(scores)] for i in range(len(sources))]

    def loader():
        return LoadedModel(
            predict=predict,
            threshold=threshold,
            calibrate=calibrate,
            info={"model": "fake", "trained_epochs": 6, "calibrated": bool(calibrate)},
        )

    return MLScorer(loader)


# ----------------------------------------------------------------------
# Function extraction
# ----------------------------------------------------------------------


def test_extracts_each_c_function_with_name_and_lines():
    units = extract_functions(TWO_FUNCTIONS_C, "c")

    assert [(u.name, u.start_line, u.end_line) for u in units] == [
        ("add", 3, 5),
        ("copy", 7, 10),
    ]
    assert units[1].code.startswith("void copy(char *s) {")
    assert units[1].code.rstrip().endswith("}")


def test_pointer_and_reference_return_types_still_name_the_function():
    c_units = extract_functions("char *dup(const char *s) { return 0; }\n", "c")
    cpp_units = extract_functions("int& pick(int& a) { return a; }\n", "cpp")

    assert [u.name for u in c_units] == ["dup"]
    assert [u.name for u in cpp_units] == ["pick"]


def test_cpp_methods_in_classes_and_out_of_line_definitions():
    code = (
        "class Box {\n"
        "public:\n"
        "    int get() { return v; }\n"
        "    int v;\n"
        "};\n"
        "int Box2::size() const { return 1; }\n"
    )

    names = [u.name for u in extract_functions(code, "cpp")]

    assert names == ["get", "Box2::size"]


def test_code_without_functions_is_scored_as_one_unit():
    code = "char b[8];\nstrcpy(b, input);\n"

    units = extract_functions(code, "c")

    assert len(units) == 1
    assert units[0].name is None
    assert units[0].code == code
    assert (units[0].start_line, units[0].end_line) == (1, 3)


# ----------------------------------------------------------------------
# score_code
# ----------------------------------------------------------------------


def test_scores_every_function_against_the_policy_threshold():
    ml_service.set_scorer(_fake([0.2, 0.9], threshold=0.5))

    result = score_code(TWO_FUNCTIONS_C, "c")

    assert result["available"] is True
    assert result["threshold"] == 0.5
    assert [(f["name"], f["score"], f["flagged"]) for f in result["functions"]] == [
        ("add", 0.2, False),
        ("copy", 0.9, True),
    ]
    assert result["max_score"] == 0.9
    assert result["flagged"] is True
    assert result["flagged_count"] == 1


def test_score_exactly_at_threshold_is_flagged():
    ml_service.set_scorer(_fake([0.3], threshold=0.3))

    result = score_code("int f() { return 0; }\n", "c")

    assert result["functions"][0]["flagged"] is True


def test_calibration_is_applied_before_thresholding():
    ml_service.set_scorer(
        _fake([0.2, 0.2], threshold=0.5, calibrate=lambda v: [x * 3 for x in v])
    )

    result = score_code(TWO_FUNCTIONS_C, "c")

    assert [f["score"] for f in result["functions"]] == [pytest.approx(0.6)] * 2
    assert result["flagged_count"] == 2


def test_function_cap_limits_work_and_reports_the_rest(monkeypatch):
    calls = []
    ml_service.set_scorer(_fake([0.1], calls=calls))
    monkeypatch.setattr(settings, "ml_max_functions", 1)

    result = score_code(TWO_FUNCTIONS_C, "c")

    assert len(calls) == 1 and len(calls[0]) == 1
    assert [f["name"] for f in result["functions"]] == ["add"]
    assert result["functions_skipped"] == 1


@pytest.mark.parametrize("language", ["python", "javascript", "java"])
def test_languages_outside_the_training_data_are_not_scored(language):
    calls = []
    ml_service.set_scorer(_fake([0.9], calls=calls))

    result = score_code("x = 1\n", language)

    assert result["available"] is False
    assert "C/C++" in result["reason"]
    assert calls == []


def test_disabled_by_setting(monkeypatch):
    monkeypatch.setattr(settings, "ml_enabled", False)

    result = score_code(TWO_FUNCTIONS_C, "c")

    assert result["available"] is False
    assert "disabled" in result["reason"]


def test_missing_checkpoint_is_reported_not_raised():
    result = score_code(TWO_FUNCTIONS_C, "c")

    assert result["available"] is False
    assert "checkpoint not found" in result["reason"]


def test_a_failing_model_does_not_fail_the_analysis():
    def predict(_sources):
        raise RuntimeError("boom")

    ml_service.set_scorer(
        MLScorer(lambda: LoadedModel(predict, 0.5, None, {}))
    )

    result = score_code(TWO_FUNCTIONS_C, "c")

    assert result["available"] is False
    assert "boom" in result["reason"]


def test_load_failure_is_remembered():
    attempts = []

    def loader():
        attempts.append(1)
        raise ModelUnavailable("nope")

    scorer = MLScorer(loader)
    ml_service.set_scorer(scorer)

    for _ in range(3):
        assert score_code(TWO_FUNCTIONS_C, "c")["reason"] == "nope"

    assert len(attempts) == 1

    scorer.reset()
    score_code(TWO_FUNCTIONS_C, "c")
    assert len(attempts) == 2


def test_unexpected_loader_exception_becomes_unavailable():
    def loader():
        raise OSError("disk gone")

    ml_service.set_scorer(MLScorer(loader))

    result = score_code(TWO_FUNCTIONS_C, "c")

    assert result["available"] is False
    assert "disk gone" in result["reason"]


# ----------------------------------------------------------------------
# Real loader guards (no torch work: they fail before the model is built)
# ----------------------------------------------------------------------


def _files(tmp_path, monkeypatch, policy):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"not a real checkpoint")
    policy_file = tmp_path / "policy.json"
    policy_file.write_text(json.dumps(policy), encoding="utf-8")
    monkeypatch.setattr(settings, "ml_checkpoint_path", str(checkpoint))
    monkeypatch.setattr(settings, "ml_policy_path", str(policy_file))
    return checkpoint, policy_file


def test_policy_not_selected_on_validation_is_refused(tmp_path, monkeypatch):
    _files(tmp_path, monkeypatch, {"selected_on": "test", "threshold": 0.4})

    with pytest.raises(ModelUnavailable, match="validation"):
        ml_service._load()


def test_policy_without_threshold_is_refused(tmp_path, monkeypatch):
    _files(tmp_path, monkeypatch, {"selected_on": "validation"})

    with pytest.raises(ModelUnavailable, match="threshold"):
        ml_service._load()


def test_policy_older_than_checkpoint_is_refused(tmp_path, monkeypatch):
    checkpoint, policy = _files(
        tmp_path, monkeypatch, {"selected_on": "validation", "threshold": 0.4}
    )
    os.utime(policy, (1_000_000, 1_000_000))
    os.utime(checkpoint, (2_000_000, 2_000_000))

    with pytest.raises(ModelUnavailable, match="older than the checkpoint"):
        ml_service._load()


def test_missing_policy_is_refused(tmp_path, monkeypatch):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"x")
    monkeypatch.setattr(settings, "ml_checkpoint_path", str(checkpoint))

    with pytest.raises(ModelUnavailable, match="decision policy not found"):
        ml_service._load()


def test_valid_files_reach_the_predictor_with_policy_threshold(tmp_path, monkeypatch):
    _files(
        tmp_path,
        monkeypatch,
        {"selected_on": "validation", "threshold": 0.37, "objective": "f1"},
    )
    seen = {}

    def fake_build(checkpoint, device):
        seen["args"] = (Path(checkpoint).name, device)
        return (lambda sources: [0.5] * len(sources)), {
            "epoch": 6,
            "config": {"model_name": "microsoft/codebert-base"},
        }

    monkeypatch.setattr(ml_service, "_build_torch_predictor", fake_build)

    loaded = ml_service._load()

    assert seen["args"] == ("best.pt", "cpu")
    assert loaded.threshold == 0.37
    assert loaded.calibrate is None
    assert loaded.info["trained_epochs"] == 6
    assert loaded.info["policy_objective"] == "f1"


# ----------------------------------------------------------------------
# API
# ----------------------------------------------------------------------


def test_analyze_returns_and_stores_ml_prediction():
    ml_service.set_scorer(_fake([0.1, 0.8], threshold=0.5))

    response = client.post(
        "/analyze", json={"code": TWO_FUNCTIONS_C, "language": "c", "filename": "x.c"}
    )

    assert response.status_code == 200
    data = response.json()
    ml = data["ml_prediction"]
    assert ml["available"] is True
    assert [f["name"] for f in ml["functions"] if f["flagged"]] == ["copy"]

    stored = client.get(f"/analysis/{data['analysis_id']}").json()
    assert stored["ml_prediction"] == ml


def test_ml_prediction_does_not_change_the_rule_based_risk():
    response_low = None
    results = []

    for scores in ([0.0], [1.0]):
        ml_service.set_scorer(_fake(scores, threshold=0.5))
        response_low = client.post(
            "/analyze", json={"code": TWO_FUNCTIONS_C, "language": "c"}
        ).json()
        results.append(response_low)

    assert results[0]["security_risk"] == results[1]["security_risk"]
    assert results[0]["vulnerabilities"] == results[1]["vulnerabilities"]
    assert results[0]["ml_prediction"]["flagged"] is False
    assert results[1]["ml_prediction"]["flagged"] is True


def test_file_upload_includes_ml_prediction():
    ml_service.set_scorer(_fake([0.9]))

    response = client.post(
        "/analyze/file",
        files={"file": ("x.c", TWO_FUNCTIONS_C.encode(), "text/plain")},
    )

    assert response.status_code == 200
    assert response.json()["ml_prediction"]["flagged_count"] == 2


def test_analysis_without_model_still_succeeds():
    response = client.post(
        "/analyze", json={"code": TWO_FUNCTIONS_C, "language": "c"}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["ml_prediction"]["available"] is False
    assert data["vulnerability_summary"]["total"] >= 1


def test_python_analysis_reports_ml_not_applicable():
    response = client.post("/analyze", json={"code": "eval(input())\n", "language": "python"})

    assert response.json()["ml_prediction"]["available"] is False


def test_health_reports_ml_status_without_loading_the_model():
    attempts = []

    def loader():
        attempts.append(1)
        raise AssertionError("health must not load the model")

    ml_service.set_scorer(MLScorer(loader))

    body = client.get("/health").json()

    assert body["checks"]["ml_model"]["status"] == "unavailable"
    assert attempts == []
    # The model is optional: its absence does not degrade the service.
    assert body["status"] in ("ok", "degraded")
    assert body["status"] == (
        "ok" if body["checks"]["storage"] == "ok" and all(body["checks"]["parsers"].values())
        else "degraded"
    )


def test_health_reports_loaded_after_first_scoring():
    ml_service.set_scorer(_fake([0.1]))
    score_code("int f() { return 0; }\n", "c")

    assert client.get("/health").json()["checks"]["ml_model"]["status"] == "loaded"


def test_health_reports_disabled(monkeypatch):
    monkeypatch.setattr(settings, "ml_enabled", False)

    assert client.get("/health").json()["checks"]["ml_model"]["status"] == "disabled"


# ----------------------------------------------------------------------
# Opt-in: the real checkpoint, end to end
# ----------------------------------------------------------------------

_REAL_CHECKPOINT = Path(__file__).resolve().parents[2] / "data/checkpoints/best_codebert.pt"
_REAL_POLICY = _REAL_CHECKPOINT.with_name("decision_policy.json")


@pytest.mark.skipif(
    os.environ.get("CODESENTINEL_ML_E2E") != "1",
    reason="set CODESENTINEL_ML_E2E=1 to score with the real trained checkpoint",
)
def test_real_checkpoint_scores_code(monkeypatch):
    monkeypatch.setattr(settings, "ml_checkpoint_path", str(_REAL_CHECKPOINT))
    monkeypatch.setattr(settings, "ml_policy_path", str(_REAL_POLICY))
    ml_service.set_scorer(MLScorer())

    result = score_code(TWO_FUNCTIONS_C, "c")

    assert result["available"] is True, result["reason"]
    assert [f["name"] for f in result["functions"]] == ["add", "copy"]
    assert all(0.0 <= f["score"] <= 1.0 for f in result["functions"])


def test_a_model_returning_the_wrong_number_of_scores_is_reported():
    ml_service.set_scorer(MLScorer(lambda: LoadedModel(lambda sources: [0.9], 0.5, None, {})))

    result = score_code(TWO_FUNCTIONS_C, "c")  # two functions, one score

    assert result["available"] is False
    assert "1 scores for 2 functions" in result["reason"]
