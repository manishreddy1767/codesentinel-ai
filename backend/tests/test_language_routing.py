"""Offline end-to-end routing tests with synthetic source and an isolated store."""

import pytest
from fastapi.testclient import TestClient

from app.cli import scan
from app.language_registry import LANGUAGES
from app.main import app
from app.services import ml_service
from backend.tests.test_language_corpus import VULNERABLE
from backend.tests.test_multilingual_registry import SAMPLES

client = TestClient(app)


@pytest.mark.parametrize("language", sorted(LANGUAGES))
def test_routes_across_detection_file_and_history(language, local_scan_doubles):
    eligible = language in ("c", "cpp")
    attempts = []

    def load():
        attempts.append(language)
        return ml_service.LoadedModel(
            lambda sources: [0.2] * len(sources), 0.5, None, {"supported_languages": ["c", "cpp"]}
        )

    ml_service.set_scorer(ml_service.MLScorer(load))
    catalog = client.get("/supported-languages").json()["languages"]
    entry = next(row for row in catalog if row["id"] == language)
    cap = entry["capabilities"]
    assert entry["parser_available"] and cap["ml_eligible"] is eligible
    assert cap["limitation"] and cap["graphs"] == ["AST", "CFG", "DFG", "CPG"]
    response = client.post("/analyze", json={"language": "auto", "code": SAMPLES[language]})
    assert response.status_code == 200
    sample = response.json()
    assert sample["language"] == language and sample["capabilities"] == cap
    assert sample["cpg_metadata"]["total_nodes"] > 0 and sample["cpg_metadata"]["total_edges"] > 0
    assert sample["ml_prediction"]["available"] is eligible
    assert sample["ml_prediction"]["unsupported_language"] is not eligible
    saved = client.get(f"/analysis/{sample['analysis_id']}").json()
    assert saved["capabilities"] == cap
    _, _, source, cwe, line = next(row for row in VULNERABLE if row[0] == language)
    filename = "fixture" + entry["extensions"][0]
    result = client.post("/analyze/file", files={"file": (filename, source.encode())}).json()
    assert result["language"] == language and result["capabilities"] == cap
    assert any(v["cwe"] == cwe and v["line"] == line for v in result["vulnerabilities"])
    assert attempts == ([language] if eligible else [])


def test_unvalidated_checkpoint_cannot_opt_in(tmp_path, local_scan_doubles):
    ml_service.set_scorer(ml_service.MLScorer(lambda: pytest.fail("unexpected checkpoint load")))
    for language in ("py", "JS", "tsx", "c#", "unknown"):
        assert ml_service.score_code("sample", language)["unsupported_language"]
    path = tmp_path / "example.py"
    path.write_text("eval(input())")
    result = scan([path], with_ml=True)
    assert result.files[0]["capabilities"]["ml_policy"] == "static_only"
    assert not result.files[0]["ml_prediction"]["available"]
    assert result.findings
    assert client.post("/analyze", json={"language": "bogus", "code": "x"}).status_code == 422
    assert client.post("/analyze", json={"language": "auto", "code": "x"}).status_code == 400


def test_auto_java_main_and_filename_precedence(local_scan_doubles):
    ml_service.set_scorer(ml_service.MLScorer(lambda: pytest.fail("unexpected checkpoint load")))
    java = {"language": "auto", "code": "public class App { public static void main(String[] args) {} }"}
    assert client.post("/analyze", json=java).json()["language"] == "java"
    named = {"language": "auto", "filename": "example.py", "code": "print('int main()')"}
    assert client.post("/analyze", json=named).json()["language"] == "python"


@pytest.mark.parametrize("threshold", [True, "0.5", -0.1, 1.1, None])
def test_bad_threshold_rejected(tmp_path, threshold):
    import json

    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"selected_on": "validation", "threshold": threshold}))
    with pytest.raises(ml_service.ModelUnavailable, match="threshold"):
        ml_service._load_policy(policy)
