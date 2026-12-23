"""
Persistent storage for analysis results.

A deliberately small SQLite store built on the standard library, so the
service gains persistence without a new dependency or an external database.

Design notes
------------
* The full API response is stored as JSON. The summary columns (language,
  score, risk level, counts) are denormalised copies used for listing and
  filtering; the JSON document is the source of truth and is what
  `GET /analysis/{id}` returns, so a stored result is byte-for-byte what the
  client originally received.
* Source code is NOT stored. A user submitting proprietary code for a scan
  has not asked for it to be retained, and the findings already carry the
  offending line. Only a SHA-256 of the submission is kept, which lets the
  history show that two scans were of identical input without keeping it.
* A new connection is opened per operation. SQLite connections must not be
  shared across threads, and FastAPI runs sync endpoints in a thread pool;
  per-call connections are the simplest correct choice at this scale.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id              TEXT PRIMARY KEY,
    created_at      TEXT NOT NULL,
    kind            TEXT NOT NULL,
    filename        TEXT,
    language        TEXT NOT NULL,
    security_score  INTEGER NOT NULL,
    risk_level      TEXT NOT NULL,
    total_findings  INTEGER NOT NULL,
    code_sha256     TEXT,
    result_json     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_analyses_created_at ON analyses (created_at);
"""

# Hard ceiling on a page of results, so a client cannot ask for the whole
# table in one request.
MAX_PAGE_SIZE = 200


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class AnalysisStore:
    """SQLite-backed store of analysis results."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._init_lock = threading.Lock()
        self._initialised = False

    # ------------------------------------------------------------------ #
    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self._ensure_schema()
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _ensure_schema(self) -> None:
        if self._initialised:
            return
        with self._init_lock:
            if self._initialised:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.path, timeout=10)
            try:
                conn.executescript(_SCHEMA)
                conn.commit()
            finally:
                conn.close()
            self._initialised = True

    # ------------------------------------------------------------------ #
    def save(
        self,
        result: dict[str, Any],
        *,
        kind: str = "snippet",
        code: str | None = None,
    ) -> dict[str, Any]:
        """Persist an API response. Returns it with `created_at` added."""

        if not result.get("analysis_id"):
            raise ValueError("result must carry an analysis_id")

        created_at = datetime.now(UTC).isoformat(timespec="seconds")
        stored = {**result, "created_at": created_at}
        risk = stored.get("security_risk") or {}
        summary = stored.get("vulnerability_summary") or {}

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO analyses (
                    id, created_at, kind, filename, language,
                    security_score, risk_level, total_findings,
                    code_sha256, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    stored["analysis_id"],
                    created_at,
                    kind,
                    stored.get("filename"),
                    stored.get("language", "unknown"),
                    int(risk.get("security_score", 0)),
                    str(risk.get("risk_level", "UNKNOWN")),
                    int(summary.get("total", 0)),
                    sha256_text(code) if code is not None else None,
                    json.dumps(stored),
                ),
            )

        return stored

    def get(self, analysis_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM analyses WHERE id = ?",
                (analysis_id,),
            ).fetchone()
        return json.loads(row["result_json"]) if row else None

    def list(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        language: str | None = None,
        risk_level: str | None = None,
    ) -> dict[str, Any]:
        """A page of summaries, newest first, plus the unpaginated total."""

        limit = max(1, min(int(limit), MAX_PAGE_SIZE))
        offset = max(0, int(offset))

        clauses, params = [], []
        if language:
            clauses.append("language = ?")
            params.append(language)
        if risk_level:
            clauses.append("risk_level = ?")
            params.append(risk_level.upper())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self._connect() as conn:
            total = conn.execute(
                # `where` joins fixed clause strings; every value is a bound parameter.
                f"SELECT COUNT(*) FROM analyses {where}", params  # codesentinel: ignore
            ).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT id, created_at, kind, filename, language,
                       security_score, risk_level, total_findings, code_sha256
                FROM analyses {where}
                ORDER BY created_at DESC, rowid DESC
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()

        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": [
                {
                    "analysis_id": r["id"],
                    "created_at": r["created_at"],
                    "kind": r["kind"],
                    "filename": r["filename"],
                    "language": r["language"],
                    "security_score": r["security_score"],
                    "risk_level": r["risk_level"],
                    "total_findings": r["total_findings"],
                    "code_sha256": r["code_sha256"],
                }
                for r in rows
            ],
        }

    def delete(self, analysis_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM analyses WHERE id = ?", (analysis_id,)
            )
        return cursor.rowcount > 0

    def stats(self) -> dict[str, Any]:
        """Aggregate counts across every stored analysis."""

        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
            findings = conn.execute(
                "SELECT COALESCE(SUM(total_findings), 0) FROM analyses"
            ).fetchone()[0]
            avg = conn.execute(
                "SELECT AVG(security_score) FROM analyses"
            ).fetchone()[0]
            by_risk = {
                r[0]: r[1]
                for r in conn.execute(
                    "SELECT risk_level, COUNT(*) FROM analyses GROUP BY risk_level"
                )
            }
            by_language = {
                r[0]: r[1]
                for r in conn.execute(
                    "SELECT language, COUNT(*) FROM analyses GROUP BY language"
                )
            }

        return {
            "total_analyses": total,
            "total_findings": findings,
            "average_security_score": round(avg, 1) if avg is not None else None,
            "by_risk_level": by_risk,
            "by_language": by_language,
        }


# ---------------------------------------------------------------------- #
# Process-wide store, resolved lazily from settings so tests can redirect it.

_store: AnalysisStore | None = None
_store_lock = threading.Lock()
current_account: ContextVar[str | None] = ContextVar("current_account", default=None)


def get_store() -> AnalysisStore:
    global _store
    from app.config import settings

    path = Path(settings.database_path)
    if account := current_account.get():
        # Stable ownership across credential rotation. Never open the legacy
        # database on behalf of a named account, including on first use.
        path = path.with_name(path.name + ".accounts") / (sha256_text(account) + ".db")
    with _store_lock:
        if _store is None or _store.path != path:
            _store = AnalysisStore(path)
        return _store
