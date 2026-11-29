"""Unit tests for the SQLite analysis store."""

import json
import sqlite3

import pytest

from app.services.storage_service import (
    MAX_PAGE_SIZE,
    AnalysisStore,
    get_store,
    sha256_text,
)


def _result(analysis_id, *, language="python", score=80, risk="LOW", total=1):
    return {
        "analysis_id": analysis_id,
        "filename": f"{analysis_id}.py",
        "language": language,
        "security_risk": {
            "security_score": score,
            "risk_level": risk,
            "severity_counts": {"LOW": total},
        },
        "vulnerability_summary": {"total": total, "severity_counts": {"LOW": total}},
        "vulnerabilities": [{"type": "X", "severity": "LOW"}] * total,
        "cpg_metadata": {},
    }


@pytest.fixture
def store(tmp_path):
    return AnalysisStore(tmp_path / "nested" / "store.db")


def test_save_then_get_round_trips_the_document(store):
    original = _result("a1")
    saved = store.save(original, code="eval(x)")

    fetched = store.get("a1")

    assert fetched == saved
    assert fetched["vulnerabilities"] == original["vulnerabilities"]
    assert "created_at" in fetched


def test_parent_directory_is_created(tmp_path):
    store = AnalysisStore(tmp_path / "a" / "b" / "c.db")
    store.save(_result("x"))
    assert (tmp_path / "a" / "b" / "c.db").exists()


def test_get_unknown_id_returns_none(store):
    assert store.get("missing") is None


def test_save_requires_an_id(store):
    with pytest.raises(ValueError):
        store.save({"language": "c"})


def test_duplicate_id_is_rejected(store):
    store.save(_result("dup"))
    with pytest.raises(sqlite3.IntegrityError):
        store.save(_result("dup"))


def test_source_code_is_never_stored(store, tmp_path):
    secret = "API_KEY = 'super-secret-value'"
    store.save(_result("s1"), code=secret)

    raw = store.path.read_bytes()
    assert b"super-secret-value" not in raw

    item = store.list()["items"][0]
    assert item["code_sha256"] == sha256_text(secret)


def test_list_is_newest_first_and_paginated(store):
    for i in range(5):
        store.save(_result(f"id{i}"))

    page = store.list(limit=2, offset=0)
    assert page["total"] == 5
    assert [i["analysis_id"] for i in page["items"]] == ["id4", "id3"]

    page2 = store.list(limit=2, offset=4)
    assert [i["analysis_id"] for i in page2["items"]] == ["id0"]


def test_list_clamps_page_size(store):
    page = store.list(limit=10_000, offset=-5)
    assert page["limit"] == MAX_PAGE_SIZE
    assert page["offset"] == 0


def test_list_filters_by_language_and_risk(store):
    store.save(_result("p", language="python", risk="LOW"))
    store.save(_result("c", language="c", risk="HIGH"))
    store.save(_result("c2", language="c", risk="LOW"))

    assert store.list(language="c")["total"] == 2
    assert store.list(risk_level="high")["total"] == 1
    only = store.list(language="c", risk_level="LOW")["items"]
    assert [i["analysis_id"] for i in only] == ["c2"]


def test_filter_values_are_parameterised_not_interpolated(store):
    store.save(_result("safe"))
    # A classic injection payload must be treated as a literal value.
    assert store.list(language="x' OR '1'='1")["total"] == 0
    assert store.list()["total"] == 1


def test_delete(store):
    store.save(_result("d"))
    assert store.delete("d") is True
    assert store.get("d") is None
    assert store.delete("d") is False


def test_stats_aggregate(store):
    assert store.stats()["average_security_score"] is None

    store.save(_result("a", language="c", score=40, risk="HIGH", total=3))
    store.save(_result("b", language="python", score=100, risk="LOW", total=0))

    stats = store.stats()
    assert stats["total_analyses"] == 2
    assert stats["total_findings"] == 3
    assert stats["average_security_score"] == 70.0
    assert stats["by_risk_level"] == {"HIGH": 1, "LOW": 1}
    assert stats["by_language"] == {"c": 1, "python": 1}


def test_stored_json_is_valid(store):
    store.save(_result("j"))
    conn = sqlite3.connect(store.path)
    try:
        (doc,) = conn.execute("SELECT result_json FROM analyses").fetchone()
    finally:
        conn.close()
    assert json.loads(doc)["analysis_id"] == "j"


def test_get_store_follows_settings(tmp_path, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "database_path", str(tmp_path / "one.db"))
    first = get_store()
    assert first is get_store()

    monkeypatch.setattr(settings, "database_path", str(tmp_path / "two.db"))
    assert get_store() is not first
