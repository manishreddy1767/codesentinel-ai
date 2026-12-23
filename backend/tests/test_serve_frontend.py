"""Serving the static frontend from the API process (used by the Docker image)."""

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.main import mount_frontend

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"


def test_frontend_restricts_asset_types_and_scripts(tmp_path):
    (tmp_path / "index.html").write_text("frontend")
    (tmp_path / "weights.pt").write_bytes(b"fixture")
    (tmp_path / "policy.json").write_text("{}")
    app = FastAPI()
    mount_frontend(app, str(tmp_path))
    client = TestClient(app)
    assert client.get("/ui/weights.pt").status_code == 404
    assert client.get("/ui/policy.json").status_code == 404
    assert "script-src 'self'" in client.get("/ui/").headers["content-security-policy"]


def _app_with_ui():
    application = FastAPI()

    @application.get("/health")
    def health():
        return {"status": "ok"}

    assert mount_frontend(application, str(FRONTEND)) is True
    return TestClient(application)


def test_pages_and_assets_are_served_under_ui():
    client = _app_with_ui()

    index = client.get("/ui/")
    assert index.status_code == 200 and "CodeSentinel" in index.text
    assert client.get("/ui/pages/analyze-code.html").status_code == 200
    script = client.get("/ui/assets/js/api.js")
    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]


def test_api_routes_are_not_shadowed():
    client = _app_with_ui()

    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ui/../backend/app/config.py").status_code == 404


def test_nothing_is_mounted_by_default():
    application = FastAPI()

    assert mount_frontend(application, None) is False
    assert TestClient(application).get("/ui/").status_code == 404


def test_a_directory_without_index_html_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="index.html"):
        mount_frontend(FastAPI(), str(tmp_path))


def test_frontend_calls_the_same_origin_when_served_under_ui():
    js = (FRONTEND / "assets" / "js" / "api.js").read_text(encoding="utf-8")

    assert 'window.location.pathname.startsWith("/ui/")' in js
    assert "window.location.origin" in js
