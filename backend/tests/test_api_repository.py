"""API tests for POST /analyze/repository (ZIP upload)."""

import io
import stat
import zipfile

import pytest
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app

client = TestClient(app)

VULN_C = b"void f(char *s) {\n    char b[8];\n    strcpy(b, s);\n}\n"
VULN_PY = b"user = input()\neval(user)\n"
CLEAN_PY = b"def add(a, b):\n    return a + b\n"


def _zip(members: dict[str, bytes], *, symlinks: dict[str, str] | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
        for name, target in (symlinks or {}).items():
            info = zipfile.ZipInfo(name)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(info, target)
    return buffer.getvalue()


def _post(payload: bytes, name="repo.zip"):
    return client.post(
        "/analyze/repository",
        files={"file": (name, payload, "application/zip")},
    )


def test_archive_entry_limit_includes_non_source(monkeypatch):
    monkeypatch.setattr(settings, "max_archive_entries", 1)
    assert _post(_zip({"ok.py": CLEAN_PY, "notes.txt": b""})).status_code == 413


def test_static_only_and_safe_member_names(tmp_path):
    marker = tmp_path / "marker"
    source = f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
    response = _post(_zip({"ok.py": source.encode(), "pkg/bad:name.py": CLEAN_PY}))
    assert response.status_code == 200
    assert response.json()["skipped"] == {"unsafe_path": 1}
    assert not marker.exists()


def test_detected_credential_is_not_saved_or_exported():
    secret = "test-credential-for-redaction"
    response = _post(_zip({"config.py": f'password = "{secret}"\n'}))
    data = response.json()
    assert data["vulnerabilities"][0]["cwe"] == "CWE-798"
    assert data["stored"] and secret not in response.text
    url = f"/analysis/{data['analysis_id']}"
    for suffix in ("", "/report?format=json", "/report?format=markdown"):
        saved = client.get(url + suffix)
        assert saved.status_code == 200 and secret not in saved.text
        assert "CWE-798" in saved.text


def test_analyzes_every_supported_file_and_aggregates():
    response = _post(_zip({"src/a.c": VULN_C, "app/b.py": VULN_PY, "app/c.py": CLEAN_PY}))

    assert response.status_code == 200
    data = response.json()

    assert data["kind"] == "repository"
    assert data["languages"] == ["c", "python"]
    assert data["language"] == "multi"
    history = client.get("/analyses", params={"language": "multi"}).json()
    assert history["items"][0]["analysis_id"] == data["analysis_id"]
    assert data["vulnerability_summary"]["files_analyzed"] == 3
    assert data["vulnerability_summary"]["files_with_findings"] == 2
    assert data["truncated"] is False

    files = {f["path"]: f for f in data["files"]}
    assert files["app/c.py"]["total_findings"] == 0
    assert files["src/a.c"]["total_findings"] >= 1

    # Every aggregated finding names the file it came from.
    assert {v["file"] for v in data["vulnerabilities"]} == {"src/a.c", "app/b.py"}
    assert data["vulnerability_summary"]["total"] == len(data["vulnerabilities"])


def test_files_with_most_findings_come_first():
    data = _post(_zip({"z_clean.py": CLEAN_PY, "a_vuln.c": VULN_C})).json()
    assert data["files"][0]["path"] == "a_vuln.c"


def test_result_is_stored_and_retrievable():
    data = _post(_zip({"a.c": VULN_C})).json()
    assert data["stored"] is True

    fetched = client.get(f"/analysis/{data['analysis_id']}").json()
    assert fetched["files"] == data["files"]

    item = client.get("/analyses").json()["items"][0]
    assert item["kind"] == "repository"


def test_single_language_repository_reports_that_language():
    data = _post(_zip({"a.py": VULN_PY, "b.py": CLEAN_PY})).json()
    assert data["language"] == "python"


def test_unsafe_paths_are_skipped_not_echoed():
    data = _post(
        _zip({"../../etc/evil.c": VULN_C, "/abs/evil.py": VULN_PY, "ok.py": CLEAN_PY})
    ).json()

    paths = [f["path"] for f in data["files"]]
    assert paths == ["ok.py"]
    assert data["skipped"]["unsafe_path"] == 2


def test_vendored_directories_are_skipped():
    data = _post(
        _zip({"node_modules/lib/x.js": b"eval(x)\n", "vendor/y.c": VULN_C, "main.py": CLEAN_PY})
    ).json()

    assert [f["path"] for f in data["files"]] == ["main.py"]
    assert data["skipped"]["vendored_directory"] == 2


def test_symlinks_are_skipped():
    data = _post(_zip({"a.py": CLEAN_PY}, symlinks={"link.c": "/etc/passwd"})).json()
    assert data["skipped"]["symlink"] == 1
    assert [f["path"] for f in data["files"]] == ["a.py"]


def test_unsupported_binary_and_empty_members_are_accounted_for():
    data = _post(
        _zip(
            {
                "README.md": b"# hi",
                "bin.c": b"\xff\xfe\x00\x01garbage",
                "empty.py": b"   \n",
                "ok.py": CLEAN_PY,
            }
        )
    ).json()

    assert data["skipped"] == {"unsupported_extension": 1, "not_utf8": 1, "empty": 1}


def test_zip_bomb_member_is_rejected_by_decompressed_size(monkeypatch):
    monkeypatch.setattr(settings, "max_upload_bytes", 1_000)
    # ~2 MB of zeros compresses to a few KB: the archive is small, the member
    # is not. The limit must apply to what decompresses.
    bomb = b"// " + b"0" * 2_000_000 + b"\n"
    payload = _zip({"bomb.c": bomb, "ok.py": CLEAN_PY})
    assert len(payload) < 50_000

    data = _post(payload).json()

    assert data["skipped"]["file_too_large"] == 1
    assert [f["path"] for f in data["files"]] == ["ok.py"]


def test_file_count_limit_truncates_explicitly(monkeypatch):
    monkeypatch.setattr(settings, "max_repository_files", 2)
    data = _post(_zip({f"f{i}.py": CLEAN_PY for i in range(5)})).json()

    assert data["vulnerability_summary"]["files_analyzed"] == 2
    assert data["truncated"] is True
    assert data["skipped"]["file_limit_reached"] == 3


def test_total_bytes_limit_truncates_explicitly(monkeypatch):
    monkeypatch.setattr(settings, "max_repository_total_bytes", len(CLEAN_PY) + 5)
    data = _post(_zip({"a.py": CLEAN_PY, "b.py": CLEAN_PY})).json()

    assert data["vulnerability_summary"]["files_analyzed"] == 1
    assert data["truncated"] is True
    assert data["skipped"]["total_size_limit_reached"] == 1


def test_archive_size_limit(monkeypatch):
    monkeypatch.setattr(settings, "max_archive_bytes", 100)
    response = _post(_zip({f"f{i}.py": CLEAN_PY * 20 for i in range(5)}))
    assert response.status_code == 413


@pytest.mark.parametrize(
    "payload, status",
    [(b"", 400), (b"this is not a zip", 400)],
)
def test_invalid_uploads(payload, status):
    assert _post(payload).status_code == status


def test_archive_with_no_source_files_is_400():
    response = _post(_zip({"README.md": b"hello", "img.png": b"\x89PNG"}))
    assert response.status_code == 400
    assert "no analyzable source files" in response.json()["detail"]


def test_uploaded_archive_name_is_reduced_to_basename():
    data = _post(_zip({"a.py": CLEAN_PY}), name="../../x/repo.zip").json()
    assert data["filename"] == "repo.zip"
