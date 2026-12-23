"""ML scoring in the analysis API (app/services/ml_service.py).

No test here loads the real CodeBERT checkpoint: the root conftest points the
scorer at missing paths, and tests that need a model install a fake one. The
real end-to-end path is covered by an opt-in test at the bottom
(CODESENTINEL_ML_E2E=1) because it needs the trained checkpoint and ~30 s of CPU.
"""

import hashlib
import io
import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, settings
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


@pytest.fixture(autouse=True)
def legacy_text_backend(monkeypatch):
    monkeypatch.setattr(settings, "ml_backend", "codebert")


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
            info={"model": "fake", "trained_epochs": 6, "calibrated": bool(calibrate),
                  "supported_languages": ["c", "cpp"]},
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


def test_offline_checkpoint_loader_uses_cached_encoder_only(monkeypatch):
    from unittest.mock import Mock

    import torch
    from transformers import AutoConfig, AutoModel

    from backend.ml.evaluation import evaluator

    checkpoint = io.BytesIO()
    torch.save({"config": {"model_name": "cached/codebert"}}, checkpoint)
    checkpoint.seek(0)
    config = Mock()
    encoder = Mock(side_effect=OSError("offline cache miss"))
    monkeypatch.setattr(AutoConfig, "from_pretrained", config)
    monkeypatch.setattr(AutoModel, "from_pretrained", encoder)
    with pytest.raises(OSError, match="offline cache miss"):
        evaluator.load_model_from_checkpoint(checkpoint, "cpu", local_files_only=True)
    config.assert_called_once_with("cached/codebert", local_files_only=True)
    encoder.assert_called_once_with("cached/codebert", config=config.return_value, local_files_only=True)


def test_missing_tokenizer_directory_disables_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ml_tokenizer_path", str(tmp_path / "absent"))
    ml_service.set_scorer(MLScorer(lambda: ml_service._build_torch_predictor(io.BytesIO(), "cpu")))
    result = score_code(TWO_FUNCTIONS_C, "c")
    assert not result["available"]
    assert "ML_TOKENIZER_PATH" in result["reason"]


def test_incomplete_local_tokenizer_is_not_replaced_by_remote(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from transformers import AutoTokenizer

    from backend.ml.evaluation import evaluator

    monkeypatch.setattr(settings, "ml_tokenizer_path", str(tmp_path))
    monkeypatch.setattr(settings, "ml_offline", False)
    monkeypatch.setattr(evaluator, "load_model_from_checkpoint", Mock(return_value=(Mock(), {})))
    load = Mock(side_effect=OSError("missing vocabulary"))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load)
    with pytest.raises(ModelUnavailable, match="tokenizer files"):
        ml_service._build_torch_predictor(io.BytesIO(), "cpu")
    load.assert_called_once_with(str(tmp_path), local_files_only=True)


@pytest.mark.parametrize("local", [False, True])
def test_chunk_truncation_survives_batching_calibration_and_api_storage(monkeypatch, tmp_path, local, local_scan_doubles):
    import torch
    from transformers import AutoTokenizer

    from backend.ml import config
    from backend.ml.evaluation import evaluator

    class Tokenizer:
        pad_token_id, bos_token_id, eos_token_id = 1, 0, 2

        def __call__(self, source, **kwargs):
            length = config.MAX_LENGTH * config.MAX_CHUNKS_PER_FUNCTION + 1 if "copy" in source else 3
            return {"input_ids": [5] * length}

    class Model(torch.nn.Module):
        def forward(self, batch_size, **kwargs):
            return torch.zeros(batch_size)

    monkeypatch.setattr(settings, "ml_batch_size", 1)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "ml_offline", True)
    monkeypatch.setattr(settings, "ml_tokenizer_path", "backend/tests" if local else None)

    def load_model(checkpoint, device, *, local_files_only):
        assert local_files_only is True
        return Model(), {"config": {"model_name": "cached/codebert"}}

    def load_tokenizer(source, *, local_files_only):
        assert local_files_only is True
        assert source == (str(Path(__file__).resolve().parent) if local else "cached/codebert")
        return Tokenizer()

    monkeypatch.setattr(evaluator, "load_model_from_checkpoint", load_model)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load_tokenizer)
    predict, _ = ml_service._build_torch_predictor(io.BytesIO(), "cpu")
    model = LoadedModel(predict, 0.6, lambda scores: [s + 0.2 for s in scores], {"supported_languages": ["c"]})
    ml_service.set_scorer(MLScorer(lambda: model))

    data = client.post("/analyze", json={"code": TWO_FUNCTIONS_C, "language": "c"}).json()
    ml = data["ml_prediction"]
    assert [(f["name"], f["truncated"], f["score"]) for f in ml["functions"]] == [
        ("add", False, 0.7), ("copy", True, 0.7)
    ]
    assert ml["functions_truncated"] == 1
    assert ml["functions_skipped"] == 0
    assert client.get(f"/analysis/{data['analysis_id']}").json()["ml_prediction"] == ml


def test_legacy_prediction_without_truncation_fields():
    from app.schemas.response import MLPrediction

    ml = MLPrediction(available=True, functions=[{"start_line": 1, "end_line": 1, "score": 0.2, "flagged": False}])
    assert ml.functions_truncated == 0
    assert ml.functions[0].truncated is False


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


def test_default_ml_paths_ignore_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ML_CHECKPOINT_PATH", raising=False)
    monkeypatch.delenv("ML_POLICY_PATH", raising=False)
    config = Settings(_env_file=None)
    root = Path(__file__).resolve().parents[2]
    assert Path(config.ml_checkpoint_path) == root / "artifacts/releases/v1.0/primary/best_codebert.pt"
    assert Path(config.ml_policy_path) == root / "releases/v1.0/hybrid_policy.json"


def test_ml_path_environment_overrides(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ML_CHECKPOINT_PATH", "custom/model.pt")
    monkeypatch.setenv("ML_POLICY_PATH", str(tmp_path / "policy.json"))
    config = Settings(_env_file=None)
    assert Path(config.ml_checkpoint_path) == Path(__file__).resolve().parents[2] / "custom/model.pt"
    assert Path(config.ml_policy_path) == tmp_path / "policy.json"


def test_missing_checkpoint_is_reported_not_raised():
    result = score_code(TWO_FUNCTIONS_C, "c")

    assert result["available"] is False
    assert "checkpoint not found" in result["reason"]


def test_a_failing_model_does_not_fail_the_analysis(caplog):
    def predict(_sources):
        raise RuntimeError("boom")

    ml_service.set_scorer(
        MLScorer(lambda: LoadedModel(predict, 0.5, None, {"supported_languages": ["c"]}))
    )

    result = score_code(TWO_FUNCTIONS_C, "c")

    assert result["available"] is False
    assert "scoring failed" in result["reason"]
    assert "boom" not in result["reason"]
    assert "boom" in caplog.text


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


def test_unexpected_loader_exception_becomes_unavailable(caplog):
    def loader():
        raise OSError("disk gone")

    ml_service.set_scorer(MLScorer(loader))

    result = score_code(TWO_FUNCTIONS_C, "c")

    assert result["available"] is False
    assert "model failed to load" in result["reason"]
    assert "disk gone" not in result["reason"]
    assert "disk gone" in caplog.text


# ----------------------------------------------------------------------
# Real loader guards (no torch work: they fail before the model is built)
# ----------------------------------------------------------------------


def _files(tmp_path, monkeypatch, policy, *, bind=True):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"not a real checkpoint")
    if bind:
        policy = {**policy, "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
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


@pytest.mark.parametrize("fields", [
    {}, {"checkpoint_sha256_16": "0" * 16}, {"checkpoint_sha256": None},
    {"checkpoint_sha256": "a" * 16}, {"checkpoint_sha256": "z" * 64},
])
def test_unverifiable_policy_is_refused(tmp_path, monkeypatch, fields):
    _files(tmp_path, monkeypatch, {"selected_on": "validation", "threshold": 0.4, **fields}, bind=False)
    monkeypatch.setattr(ml_service, "_build_torch_predictor", lambda *_: pytest.fail("loaded unverified model"))
    with pytest.raises(ModelUnavailable, match="regenerate"):
        ml_service._load()


def test_policy_for_different_checkpoint_is_refused(tmp_path, monkeypatch):
    checkpoint, policy = _files(
        tmp_path, monkeypatch, {"selected_on": "validation", "threshold": 0.4}
    )
    checkpoint.write_bytes(b"replacement")
    os.utime(checkpoint, (1_000_000, 1_000_000))
    os.utime(policy, (2_000_000, 2_000_000))

    with pytest.raises(ModelUnavailable, match="SHA-256 mismatch"):
        ml_service._load()


def test_missing_policy_is_refused(tmp_path, monkeypatch):
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"x")
    monkeypatch.setattr(settings, "ml_checkpoint_path", str(checkpoint))

    with pytest.raises(ModelUnavailable, match="decision policy not found"):
        ml_service._load()


@pytest.mark.parametrize("payload", [
    {}, {"config": {"dataset": "CrossVul"}}, {"languages": []},
    {"extra": {"languages": ["unknown"]}}, {"languages": ["c"], "config": {"languages": ["python"]}},
    {"languages": ["Python", "JS"]}, {"languages": ["c", "python"]},
    {"languages": ["c"], "dataset": "CrossVul"},
])
def test_unknown_checkpoint_languages_fail_closed(tmp_path, monkeypatch, payload):
    _files(tmp_path, monkeypatch, {"selected_on": "validation", "threshold": 0.5})
    monkeypatch.setattr(ml_service, "_build_torch_predictor", lambda *_: (pytest.fail, payload))
    result = score_code(TWO_FUNCTIONS_C, "c")
    assert not result["available"]
    assert "language" in result["reason"]


def test_legacy_primevul_identity(monkeypatch):
    digest = hashlib.sha256(b"legacy").hexdigest()
    monkeypatch.setattr(ml_service, "_PRIMEVUL_SHA256_PREFIX", digest[:16])
    assert ml_service._checkpoint_languages({}, digest) == ["c", "cpp"]
    assert ml_service._checkpoint_languages({"config": {"dataset": "PrimeVul"}}, digest) == ["c", "cpp"]
    assert ml_service._checkpoint_languages({"extra": {"languages": ["C++"]}}, digest) == ["cpp"]


def test_valid_files_reach_the_predictor_with_policy_threshold(tmp_path, monkeypatch):
    checkpoint, policy = _files(
        tmp_path,
        monkeypatch,
        {"selected_on": "validation", "threshold": 0.37, "objective": "f1"},
    )
    os.utime(policy, (1_000_000, 1_000_000))
    os.utime(checkpoint, (2_000_000, 2_000_000))
    seen = {}

    def fake_build(checkpoint, device):
        assert checkpoint.read() == b"not a real checkpoint"
        seen["args"] = (Path(checkpoint.name).name, device)
        return (lambda sources: [0.5] * len(sources)), {
            "epoch": 6,
            "config": {"model_name": "microsoft/codebert-base", "supported_languages": ["C++"]},
        }

    monkeypatch.setattr(ml_service, "_build_torch_predictor", fake_build)

    loaded = ml_service._load()

    assert seen["args"] == ("best.pt", "cpu")
    assert loaded.threshold == 0.37
    assert loaded.calibrate is None
    assert loaded.info["trained_epochs"] == 6
    assert loaded.info["policy_objective"] == "f1"
    assert loaded.info["supported_languages"] == ["cpp"]
    ml_service.set_scorer(MLScorer(lambda: loaded))
    assert not score_code(TWO_FUNCTIONS_C, "c")["available"]
    assert not score_code("def f(): return 1", "python")["available"]
    assert score_code("int f(){return 1;}", "C++")["available"]


# ----------------------------------------------------------------------
# API
# ----------------------------------------------------------------------


def test_analyze_returns_and_stores_ml_prediction(local_scan_doubles):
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


def test_ml_prediction_does_not_change_the_rule_based_risk(local_scan_doubles):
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


def test_file_upload_includes_ml_prediction(local_scan_doubles):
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
    ml_service.set_scorer(MLScorer(lambda: LoadedModel(lambda sources: [0.9], 0.5, None, {"supported_languages": ["c"]})))

    result = score_code(TWO_FUNCTIONS_C, "c")  # two functions, one score

    assert result["available"] is False
    assert "1 scores for 2 functions" in result["reason"]
