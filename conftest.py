"""
Pytest path setup for the whole repository.

The two test suites import from different roots:

    backend/tests/test_api.py etc.  ->  `import app.services...`   needs backend/
    backend/tests/test_ml_*.py      ->  `import backend.ml...`     needs the repo root

So neither working directory satisfies both, and running the full suite from a
single place used to fail collection with ModuleNotFoundError no matter which
directory you picked. Putting both roots on sys.path here makes
`python -m pytest backend/tests/` work from the repository root.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "backend"

for path in (ROOT, BACKEND):
    entry = str(path)
    if entry not in sys.path:
        sys.path.insert(0, entry)


# `legacy/` holds a superseded parallel implementation kept for reference only
# (see legacy/README.md). Its tests target an API that no longer exists, so
# collecting them would report failures for code that is intentionally retired.
collect_ignore_glob = ["legacy/*"]


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_analysis_store(tmp_path, monkeypatch):
    """Point the analysis store at a per-test SQLite file.

    Without this, every API test would write into the developer's real
    `data/codesentinel.db`, and tests would see each other's analyses.
    ML tests never import `app`, so the import is guarded.
    """

    try:
        from app.config import settings
    except ImportError:
        yield
        return

    monkeypatch.setattr(settings, "database_path", str(tmp_path / "test.db"))
    yield
