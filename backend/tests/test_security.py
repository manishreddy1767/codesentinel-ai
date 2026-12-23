"""API key, rate limiting and CORS settings for a hosted deployment."""

import pytest
from fastapi.testclient import TestClient

from app.api.security import RateLimiter
from app.config import Settings, settings
from app.main import app

client = TestClient(app)
SNIPPET = {"code": "int x;", "language": "c"}


def test_both_controls_are_off_by_default(monkeypatch):
    for name in ("API_KEY", "RATE_LIMIT_PER_MINUTE"):
        monkeypatch.delenv(name, raising=False)
    defaults = Settings(_env_file=None)

    assert defaults.api_key is None
    assert defaults.rate_limit_per_minute == 0
    assert client.post("/analyze", json=SNIPPET).status_code == 200


# ----------------------------------------------------------------------
# API key
# ----------------------------------------------------------------------


@pytest.fixture
def with_key(monkeypatch):
    monkeypatch.setattr(settings, "api_key", "s3cret-key")


@pytest.mark.parametrize("method, path", [
    ("post", "/analyze"), ("get", "/analyses"), ("get", "/analyses/stats"),
    ("get", "/supported-languages"), ("get", "/analysis/abc"),
])
def test_protected_routes_need_the_key(with_key, method, path):
    kwargs = {"json": SNIPPET} if method == "post" else {}

    missing = getattr(client, method)(path, **kwargs)
    wrong = getattr(client, method)(path, headers={"X-API-Key": "nope"}, **kwargs)

    assert missing.status_code == 401 and wrong.status_code == 401
    assert "s3cret" not in missing.text


def test_correct_key_is_accepted(with_key):
    response = client.post("/analyze", json=SNIPPET, headers={"X-API-Key": "s3cret-key"})

    assert response.status_code == 200


def test_auth_precedes_multipart_processing(with_key):
    response = client.post("/analyze/file", headers={"Content-Type": "multipart/form-data"})
    assert response.status_code == 401
    assert client.delete("/analysis/example").status_code == 401
    assert client.get("/analysis/example/report").status_code == 401


def test_ingress_counts_streamed_bytes(monkeypatch):
    monkeypatch.setattr(settings, "max_upload_bytes", 16)
    prefix = b'--boundary\r\nContent-Disposition: form-data; name="file"; filename="source.py"\r\n\r\n'
    parts = [prefix, b"x" * 33000, b"x" * 33000, b"\r\n--boundary--\r\n"]
    for body in (b"".join(parts), iter(parts)):
        response = client.post("/analyze/file", content=body, headers={
            "Content-Type": "multipart/form-data; boundary=boundary",
        })
        assert response.status_code == 413


def test_origin_outside_allowlist():
    response = client.options("/analyze", headers={
        "Origin": "https://untrusted.invalid", "Access-Control-Request-Method": "POST",
    })
    assert response.status_code == 400
    assert "access-control-allow-origin" not in response.headers


def test_browser_write_origins():
    for origin in ("null", "https://untrusted.invalid"):
        headers = {"Origin": origin}
        assert client.post("/analyze", json=SNIPPET, headers=headers).status_code == 403
        assert client.delete("/analysis/example", headers=headers).status_code == 403
    headers = {"Origin": str(client.base_url).rstrip("/")}
    assert client.post("/analyze", json=SNIPPET, headers=headers).status_code == 200


def test_health_stays_open_for_load_balancers(with_key):
    assert client.get("/health").status_code == 200
    assert client.get("/").status_code == 200


def test_file_and_repository_uploads_need_the_key(with_key):
    files = {"file": ("a.c", b"int x;", "text/plain")}

    assert client.post("/analyze/file", files=files).status_code == 401
    assert client.post("/analyze/repository", files={"file": ("r.zip", b"PK", "application/zip")}).status_code == 401


# ----------------------------------------------------------------------
# Rate limit
# ----------------------------------------------------------------------


def test_rate_limit_returns_429_with_retry_after(monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_per_minute", 3)

    codes = [client.post("/analyze", json=SNIPPET).status_code for _ in range(4)]

    assert codes == [200, 200, 200, 429]
    blocked = client.post("/analyze", json=SNIPPET)
    assert int(blocked.headers["Retry-After"]) >= 1


def test_rate_limit_applies_to_analysis_not_to_reads(monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_per_minute", 1)

    assert client.post("/analyze", json=SNIPPET).status_code == 200
    assert client.post("/analyze", json=SNIPPET).status_code == 429
    for _ in range(5):
        assert client.get("/analyses").status_code == 200


def test_token_bucket_refills_over_time():
    now = [0.0]
    bucket = RateLimiter(clock=lambda: now[0])

    assert [bucket.check("ip", 2) for _ in range(3)][:2] == [0.0, 0.0]
    wait = bucket.check("ip", 2)
    assert wait == pytest.approx(30.0, abs=0.5)   # 2/min -> one token per 30 s

    now[0] += 30.0
    assert bucket.check("ip", 2) == 0.0
    assert bucket.check("other-ip", 2) == 0.0     # buckets are per client


def test_idle_buckets_are_pruned():
    now = [0.0]
    bucket = RateLimiter(clock=lambda: now[0])
    bucket.check("ip", 5)

    now[0] += 3600
    bucket.prune(max_idle_seconds=600)

    assert bucket._buckets == {}


# ----------------------------------------------------------------------
# CORS
# ----------------------------------------------------------------------


def test_cors_never_allows_credentials_and_allows_the_key_header():
    response = client.options(
        "/analyze",
        headers={
            "Origin": "http://localhost:5500",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-api-key",
        },
    )

    assert response.status_code == 200
    assert response.headers.get("access-control-allow-credentials") is None
    assert "x-api-key" in response.headers["access-control-allow-headers"].lower()
