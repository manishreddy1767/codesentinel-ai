"""Production checks use isolated storage and never train or open a dataset."""
import hashlib
import io
import json
import os
import threading
import zipfile

import pytest
import torch
from fastapi.testclient import TestClient

from app.api.scan_runtime import close_workers
from app.cli import render_markdown, render_sarif, render_text, scan
from app.config import settings
from app.main import app
from app.services import ml_service as ml
from backend.ml.hybrid_inference import HybridPredictor, check_schema

MANIFEST = json.loads(ml._PRODUCTION.read_bytes())
POLICY = MANIFEST["policy"]
C = "int add(int a, int b) { return a + b; }"
CPP = "int twice(int x) { return x * 2; }"


def test_pinned_policy_and_relations():
    check_schema(MANIFEST)
    assert hashlib.sha256(ml._PRODUCTION.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == ml._PRODUCTION_SHA
    assert ml._load_policy(ml._PRODUCTION.with_name("hybrid_policy.json")) == POLICY
    assert POLICY["threshold"] == 0.642432451248169
    assert POLICY["fp"] / (POLICY["fp"] + POLICY["tn"]) <= 0.05
    assert POLICY["checkpoint_sha256"] == MANIFEST["checkpoint"]["sha256"]
    with pytest.raises(ValueError, match="relation"):
        check_schema({**MANIFEST, "relations": {}})


def test_changed_policy_or_vocabulary_is_rejected_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ml_checkpoint_path", str(tmp_path / "model.pt"))
    (tmp_path / "node_types.json").write_bytes(b"{}")
    with pytest.raises(ml.ModelUnavailable, match="policy"):
        ml._load_hybrid(io.BytesIO(), {**POLICY, "threshold": 0.63}, POLICY["checkpoint_sha256"])
    with pytest.raises(ml.ModelUnavailable, match="vocabulary"):
        ml._load_hybrid(io.BytesIO(), POLICY, POLICY["checkpoint_sha256"])


def test_threshold_equality_and_skipped_graph_identity():
    model = ml.LoadedModel(lambda sources: [None, (POLICY["threshold"], True)], POLICY["threshold"], None,
                           {"name": MANIFEST["name"], "supported_languages": ["c", "cpp"]})
    ml.set_scorer(ml.MLScorer(lambda: model))
    result = ml.score_code(C + "\n" + CPP, "c")
    assert result["functions_skipped"] == result["flagged_count"] == result["functions_truncated"] == 1
    assert result["functions"][0]["name"] == "twice"
    assert result["max_score"] == result["threshold"]
    assert result["functions"][0]["threshold_margin"] == 0
    assert result["unscored"] == [{"name": "add", "start_line": 1, "end_line": 1, "reason": "extraction_failure"}]


def test_static_findings_and_function_predictions_are_separate(tmp_path):
    model = ml.LoadedModel(lambda sources: ["parse_failure", (0.9, True)], POLICY["threshold"], None,
                           {"name": MANIFEST["name"], "supported_languages": ["c", "cpp"]})
    ml.set_scorer(ml.MLScorer(lambda: model))
    path = tmp_path / "sample.c"
    path.write_text("void copy(char *s) {\n char buf[8];\n strcpy(buf,s);\n}\n" + CPP)
    result = scan([path], with_ml=True)
    assert [f["line"] for f in result.findings] == [3]
    assert result.findings == scan([path], with_ml=False).findings
    sarif = json.loads(render_sarif(result))["runs"][0]
    assert len(sarif["results"]) == 1
    prediction = sarif["properties"]["functionReviews"][0]["prediction"]
    assert prediction["functions"][0]["start_line"] == 5
    assert prediction["unscored"][0]["reason"] == "parse_failure"
    for report in (render_text(result), render_markdown(result, "example")):
        assert "twice" in report and "parse_failure" in report and "margin" in report.lower()
        assert "Hybrid R-GCN V2" in report and "statistical confidence" in report


def test_cuda_failure_retries_function_on_cpu(monkeypatch):
    predictor = object.__new__(HybridPredictor)
    predictor.lock = threading.Lock()
    predictor.encoder = type("Encoder", (), {"device": torch.device("cuda")})()
    attempts = []

    def forward(_source):
        assert torch.is_inference_mode_enabled()
        attempts.append(predictor.encoder.device.type)
        if len(attempts) == 1:
            raise torch.cuda.OutOfMemoryError("synthetic")
        return (0.4, False)

    monkeypatch.setattr(predictor, "prepare", lambda source: (source,))
    monkeypatch.setattr(predictor, "_forward", forward)
    monkeypatch.setattr(predictor, "_move", lambda device: setattr(predictor.encoder, "device", torch.device(device)))
    assert predictor([C, CPP]) == [(0.4, False), (0.4, False)]
    assert attempts == ["cuda", "cpu", "cpu"]


def test_standalone_source_keeps_whitespace_and_rejects_nonfinite_scores():
    source = "\n  " + C + "\n"
    seen = []

    def predict(sources):
        seen.extend(sources)
        return [float("nan")]

    model = ml.LoadedModel(predict, POLICY["threshold"], None,
                           {"name": MANIFEST["name"], "supported_languages": ["c"]})
    ml.set_scorer(ml.MLScorer(lambda: model))
    assert not ml.score_code(source, "c")["available"]
    assert seen == [source]


@pytest.mark.skipif(os.getenv("CODESENTINEL_HYBRID_E2E") != "1", reason="requires local frozen release and encoder")
@pytest.mark.parametrize("device", ["cpu", "auto"])
def test_frozen_scanner(device, monkeypatch, tmp_path):
    monkeypatch.setattr(ml, "_build_torch_predictor", lambda *_: pytest.fail("legacy loader used"))
    monkeypatch.setattr(settings, "ml_backend", "hybrid")
    monkeypatch.setattr(settings, "ml_device", device)
    monkeypatch.setattr(settings, "ml_checkpoint_path", str(ml._ROOT / MANIFEST["checkpoint"]["path"]))
    monkeypatch.setattr(settings, "ml_policy_path", str(ml._PRODUCTION.with_name("hybrid_policy.json")))
    client = TestClient(app)
    assert client.get("/health").json()["checks"]["ml_model"]["status"] == "not_loaded"
    response = client.post("/analyze", json={"code": C, "language": "c"})
    assert response.status_code == 200, response.text[:200]
    result = response.json()
    info = result["ml_prediction"]
    assert info["available"], info["reason"]
    assert info["model"]["name"] == MANIFEST["name"]
    assert info["model"]["epoch"] == 2 and info["model"]["checkpoint_sha256"] == POLICY["checkpoint_sha256"]
    assert info["scope"] == "function" and info["unscored"] == []
    assert info["functions"][0]["threshold_margin"] == info["max_score"] - info["threshold"]
    assert info["model"]["device"] == ("cuda" if device == "auto" and torch.cuda.is_available() else "cpu")
    assert info["threshold"] == POLICY["threshold"]
    assert 0 <= info["max_score"] <= 1
    assert client.get("/health").json()["checks"]["ml_model"]["status"] == "loaded"
    assert client.get("/analysis/" + result["analysis_id"]).json()["ml_prediction"] == info
    assert MANIFEST["name"] in client.get("/analysis/" + result["analysis_id"] + "/report?format=markdown").text
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("empty.c", "int global;")
        z.writestr("code.cpp", CPP)
        z.writestr("doc.py", "print(1)")
    repo = client.post("/analyze/repository", files={"file": ("src.zip", archive.getvalue())}).json()
    assert repo["ml_summary"]["files_scored"] == repo["ml_summary"]["files_without_graph"] == 1
    assert repo["ml_summary"]["functions_scored"] == repo["ml_summary"]["functions_unscored"] == 1
    by_path = {f["path"]: f for f in repo["files"]}
    assert by_path["empty.c"]["ml_prediction"]["unscored"][0]["reason"] == "parse_failure"
    assert by_path["code.cpp"]["ml_prediction"]["model"]["checkpoint_sha256"] == POLICY["checkpoint_sha256"]
    # Release the server's independent GPU copy before loading CLI weights.
    close_workers()
    path = tmp_path / "input.cpp"
    path.write_text(CPP)
    assert "ML max" in render_text(scan([path], with_ml=True))
    assert not ml.score_code("print(1)", "python")["available"]
