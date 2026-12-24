"""Synthetic API boundary checks with real spawned workers and isolated history."""

import io
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from app.api import scan_runtime
from app.config import settings
from app.language_registry import LANGUAGES
from app.main import app
from backend.tests.test_language_corpus import SAFE


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "ml_enabled", False)
    with TestClient(app) as api:
        yield api


def upload(client, source, name="sample.py"):
    return client.post("/analyze/file", files={"file": (name, source)})


def test_size_boundary_and_unsupported_inputs(client):
    prefix = b"print(1)\n#"
    large = prefix + b"x" * (settings.max_upload_bytes - len(prefix))
    assert upload(client, large).status_code == 200
    assert upload(client, large + b"x").status_code == 413
    for data in (b"\xff", b"\0\0", b"print(1)\0"):
        assert upload(client, data).status_code == 400
    assert upload(client, b"hello", "unknown.xyz").status_code == 400
    assert client.post("/analyze", json={"code": "test", "language": "unknown"}).status_code == 422
    assert client.get("/analyses").json()["total"] == 1


@pytest.mark.parametrize("language,code", [("python", "def broken(:\n    return ("), ("c", "int main( {")])
def test_partial_parse_is_visible_and_stored(client, language, code):
    result = client.post("/analyze", json={"language": language, "code": code})
    assert result.status_code == 200
    body = result.json()
    warning = body["capabilities"]["parse_warning"]
    assert "Syntax errors" in warning
    path = f"/analysis/{body['analysis_id']}"
    assert client.get(path).json()["capabilities"]["parse_warning"] == warning
    assert warning in client.get(path + "/report").text


def test_depth_limit_and_recovery(client):
    nested = b"x=" + b"(" * 1100 + b"1" + b")" * 1100
    response = upload(client, nested)
    assert response.status_code == 400
    assert "nesting" in response.json()["detail"]
    assert client.get("/analyses").json()["total"] == 0
    assert upload(client, b"print(1)").status_code == 200


def test_mixed_archive_partial_coverage(client):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for lang, spec in LANGUAGES.items():
            code = next(code for language, _, code in SAFE if language == lang)
            archive.writestr(f"src/{lang}{spec.extensions[0]}", code)
        archive.writestr("bad.py", "def broken(:\n    return (")
        archive.writestr("binary.c", b"\0\0")
        archive.writestr("unknown.xyz", b"unknown")
        archive.writestr("oversized.py", b"#" * (settings.max_upload_bytes + 1))
    response = client.post("/analyze/repository", files={"file": ("mix.zip", buf.getvalue())})
    assert response.status_code == 200
    result = response.json()
    assert set(result["languages"]) == set(LANGUAGES)
    assert result["vulnerability_summary"]["files_analyzed"] == len(LANGUAGES) + 1
    assert result["skipped"] == {"binary": 1, "unsupported_extension": 1, "file_too_large": 1}
    bad = next(item for item in result["files"] if item["path"] == "bad.py")
    assert bad["capabilities"]["parse_warning"]
    report = client.get(f"/analysis/{result['analysis_id']}/report").text
    assert "Partial analysis" in report and "bad.py" in report


def test_parallel_admission_and_recovery(client, monkeypatch):
    # Hold both exchanges at the same boundary, independent of machine speed.
    ready = threading.Barrier(3, timeout=30)
    release = threading.Event()
    exchange = scan_runtime._Worker.exchange

    def blocked(worker, operation, args):
        ready.wait()
        assert release.wait(30)
        return exchange(worker, operation, args)

    with monkeypatch.context() as patch, ThreadPoolExecutor(2) as pool:
        patch.setattr(scan_runtime._Worker, "exchange", blocked)
        jobs = [pool.submit(upload, client, b"print(1)", f"{i}.py") for i in range(2)]
        try:
            ready.wait()
            assert client.get("/health").status_code == 200
            rejected = upload(client, b"print(2)")
            assert rejected.status_code == 503 and int(rejected.headers["Retry-After"]) > 0
        finally:
            release.set()
        results = [job.result().json() for job in jobs]
        assert [row["filename"] for row in results] == ["0.py", "1.py"]
        assert len({row["analysis_id"] for row in results}) == 2
    assert upload(client, b"print(3)").status_code == 200
    assert client.get("/analyses").json()["total"] == 3


def test_api_deadline_does_not_persist_partial_history(client, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(settings, "analysis_timeout_seconds", 0.001)
        assert upload(client, b"print(1)").status_code == 504
    assert client.get("/analyses").json()["total"] == 0
    assert upload(client, b"print(2)").status_code == 200
    assert client.get("/analyses").json()["total"] == 1
