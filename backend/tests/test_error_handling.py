"""Unexpected failures return a generic 500 unless DEBUG is on."""

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, settings
from app.main import app

client = TestClient(app, raise_server_exceptions=False)

SECRET = "C:/internal/path/leaked.py line 42"


@pytest.fixture
def broken_analyzer(monkeypatch, local_scan_doubles):
    def boom(*args, **kwargs):
        raise RuntimeError(SECRET)

    monkeypatch.setattr("app.api.analyze.analyze_code", boom)
    monkeypatch.setattr("app.api.analyze_file.analyze_code", boom)


def test_debug_is_off_by_default(monkeypatch):
    monkeypatch.delenv("DEBUG", raising=False)

    assert Settings(_env_file=None).debug is False


@pytest.mark.parametrize("endpoint", ["snippet", "file"])
def test_internal_error_hides_details_when_debug_is_off(broken_analyzer, monkeypatch, endpoint):
    monkeypatch.setattr(settings, "debug", False)

    if endpoint == "snippet":
        response = client.post("/analyze", json={"code": "int x;", "language": "c"})
    else:
        response = client.post("/analyze/file", files={"file": ("a.c", b"int x;", "text/plain")})

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert SECRET not in detail
    assert "RuntimeError" not in detail
    assert "error id" in detail


def test_internal_error_shows_details_when_debug_is_on(broken_analyzer, monkeypatch):
    monkeypatch.setattr(settings, "debug", True)

    response = client.post("/analyze", json={"code": "int x;", "language": "c"})

    assert response.status_code == 500
    assert SECRET in response.json()["detail"]


def test_internal_error_is_logged_with_the_same_id(broken_analyzer, monkeypatch, caplog):
    monkeypatch.setattr(settings, "debug", False)

    with caplog.at_level("ERROR", logger="codesentinel.errors"):
        response = client.post("/analyze", json={"code": "int x;", "language": "c"})

    error_id = response.json()["detail"].split("error id ")[1].rstrip(").")
    assert any(error_id in record.getMessage() for record in caplog.records)
    assert any(SECRET in str(record.exc_info[1]) for record in caplog.records if record.exc_info)


def test_bad_input_still_gets_a_clear_400(monkeypatch):
    monkeypatch.setattr(settings, "debug", False)

    response = client.post("/analyze/file", files={"file": ("a.xyz", b"x", "text/plain")})

    assert response.status_code == 400
    assert ".xyz" in response.json()["detail"]
