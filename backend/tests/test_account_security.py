"""Account boundaries use the real API, scan workers and per-test SQLite directory."""

import hashlib
import io
import secrets
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import Settings, settings
from app.main import app


def digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


def credentials():
    return {"X-API-Key": secrets.token_urlsafe(32)}


def test_named_account_ownership_and_rotation(monkeypatch):
    client = TestClient(app)
    snippet = {"language": "python", "code": "print(1)"}
    old = client.post("/analyze", json=snippet).json()["analysis_id"]
    alice, bob = credentials(), credentials()
    accounts = {"alice": digest(alice["X-API-Key"]), "bob": digest(bob["X-API-Key"])}
    monkeypatch.setattr(settings, "account_key_hashes", accounts)
    monkeypatch.setattr(settings, "api_key", "legacy")
    for headers in ({}, {"X-API-Key": "legacy"}, credentials()):
        assert client.get("/analyses", headers=headers).status_code == 401
        assert client.post("/analyze", headers=headers, json=snippet).status_code == 401
    assert client.get(f"/analysis/{old}", headers=alice).status_code == 404
    assert client.get("/analyses", headers=alice).json()["total"] == 0
    assert client.post("/analyze", json={**snippet, "owner": "bob"}, headers=alice).status_code == 422
    first = client.post("/analyze", json=snippet, headers=alice).json()
    second = client.post("/analyze/file", files={"file": ("test.py", b"print(2)")}, headers=bob).json()
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("sample.py", "print(3)")
    third = client.post("/analyze/repository", files={"file": ("test.zip", archive.getvalue())}, headers=bob).json()
    for result, owner, other in [(first, alice, bob), (second, bob, alice), (third, bob, alice)]:
        path = f"/analysis/{result['analysis_id']}"
        for suffix in ("", "/report?format=json", "/report?format=markdown"):
            assert client.get(path + suffix, headers=other).status_code == 404
            assert client.get(path + suffix, headers=owner).status_code == 200
        assert client.delete(path, headers=other).status_code == 404
        assert client.get(path, headers=owner).status_code == 200

    def totals(headers):
        page = client.get("/analyses", headers=headers).json()
        stats = client.get("/analyses/stats", headers=headers).json()
        return page["total"], stats["total_analyses"]

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(totals, [alice, bob] * 3)) == [(1, 1), (2, 2)] * 3
    rotated = credentials()
    accounts["alice"] = digest(rotated["X-API-Key"])
    assert client.get("/analyses", headers=alice).status_code == 401
    assert client.delete(f"/analysis/{first['analysis_id']}", headers=rotated).status_code == 204
    assert totals(rotated) == (0, 0)
    assert totals(bob) == (2, 2)


@pytest.mark.parametrize("accounts", [{}, {"a": "bad"}, {"a": "0" * 64, "b": "0" * 64}, {"..": "0" * 64}])
def test_invalid_accounts_fail_closed(accounts):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, account_key_hashes=accounts)


@pytest.mark.parametrize("source", ["env", "dotenv"])
def test_null_accounts_cannot_select_legacy_mode(monkeypatch, tmp_path, source):
    monkeypatch.delenv("ACCOUNT_KEY_HASHES", raising=False)
    assert Settings(_env_file=None).account_key_hashes == {}
    env_file = tmp_path / ".env"
    if source == "env":
        monkeypatch.setenv("ACCOUNT_KEY_HASHES", "null")
    else:
        env_file.write_text("ACCOUNT_KEY_HASHES=null\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="account_key_hashes"):
        Settings(_env_file=env_file)


def test_remote_legacy_access_denied(monkeypatch):
    client = TestClient(app, client=("192.0.2.1", 1234))
    assert client.get("/analyses").status_code == 401
    monkeypatch.setattr(settings, "api_key", "legacy")
    assert client.get("/analyses", headers={"X-API-Key": "legacy"}).status_code == 401
    key = credentials()
    monkeypatch.setattr(settings, "account_key_hashes", {"test": digest(key["X-API-Key"])})
    assert client.get("/analyses", headers=key).status_code == 200
    assert client.get("/analyses", headers=list(key.items()) * 2).status_code == 400


def test_transformers_serving_is_not_registered():
    client = TestClient(app)
    for path in ("/load_model", "/v1/audio/transcriptions"):
        assert client.post(path).status_code == 404
    for key in ("model", "model_id", "checkpoint", "trust_remote_code"):
        payload = {"code": "print(1)", "language": "python", key: "untrusted"}
        assert client.post("/analyze", json=payload).status_code == 422
    schema = app.openapi()
    assert set(schema["components"]["schemas"]["AnalyzeRequest"]["properties"]) == {"language", "code", "filename"}
    assert {p for p, methods in schema["paths"].items() if "post" in methods} == {
        "/analyze", "/analyze/file", "/analyze/repository",
    }
