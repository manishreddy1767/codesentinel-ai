"""API tests for persisted analyses: /analyses, /analysis/{id}."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

VULNERABLE_C = "void f(char *s) {\n    char b[8];\n    strcpy(b, s);\n}\n"


def _analyze(code=VULNERABLE_C, language="c", filename="a.c"):
    response = client.post(
        "/analyze", json={"code": code, "language": language, "filename": filename}
    )
    assert response.status_code == 200
    return response.json()


def test_analyze_response_is_marked_stored():
    data = _analyze()
    assert data["stored"] is True
    assert data["created_at"]


def test_stored_analysis_round_trips_unchanged():
    data = _analyze()

    fetched = client.get(f"/analysis/{data['analysis_id']}")

    assert fetched.status_code == 200
    body = fetched.json()
    assert body["vulnerabilities"] == data["vulnerabilities"]
    assert body["security_risk"] == data["security_risk"]
    assert body["filename"] == "a.c"


def test_file_upload_is_also_stored():
    response = client.post(
        "/analyze/file", files={"file": ("x.py", b"eval(input())\n", "text/plain")}
    )
    analysis_id = response.json()["analysis_id"]

    listing = client.get("/analyses").json()
    item = next(i for i in listing["items"] if i["analysis_id"] == analysis_id)
    assert item["kind"] == "file"
    assert item["language"] == "python"


def test_unknown_analysis_is_404():
    assert client.get("/analysis/does-not-exist").status_code == 404


def test_list_newest_first_with_pagination():
    ids = [_analyze(filename=f"f{i}.c")["analysis_id"] for i in range(3)]

    page = client.get("/analyses", params={"limit": 2}).json()

    assert page["total"] == 3
    assert [i["analysis_id"] for i in page["items"]] == [ids[2], ids[1]]


def test_list_filters_by_language():
    _analyze()
    _analyze(code="print(1)\n", language="python", filename="p.py")

    page = client.get("/analyses", params={"language": "python"}).json()

    assert page["total"] == 1
    assert page["items"][0]["language"] == "python"


def test_list_rejects_bad_filters():
    assert client.get("/analyses", params={"language": "cobol"}).status_code == 400
    assert client.get("/analyses", params={"risk_level": "nope"}).status_code == 400
    assert client.get("/analyses", params={"limit": 0}).status_code == 422
    assert client.get("/analyses", params={"limit": 10_000}).status_code == 422


def test_stats_route_is_not_captured_as_an_id():
    _analyze()
    stats = client.get("/analyses/stats")
    assert stats.status_code == 200
    assert stats.json()["total_analyses"] == 1


def test_delete_analysis():
    analysis_id = _analyze()["analysis_id"]

    assert client.delete(f"/analysis/{analysis_id}").status_code == 204
    assert client.get(f"/analysis/{analysis_id}").status_code == 404
    assert client.delete(f"/analysis/{analysis_id}").status_code == 404


def test_listing_never_contains_source_code():
    _analyze(code="password = 'hunter2-very-secret'\neval(input())\n", language="python")
    raw = client.get("/analyses").text
    assert "hunter2-very-secret" not in raw


def test_storage_failure_does_not_lose_the_analysis(monkeypatch):
    from app.services import result_service

    class Broken:
        def save(self, *args, **kwargs):
            raise OSError("disk is read-only")

    monkeypatch.setattr(result_service, "get_store", lambda: Broken())

    data = _analyze()

    assert data["stored"] is False
    assert data["vulnerabilities"], "findings must still be returned"
