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
    monkeypatch.setattr(settings, "api_key", None)
    monkeypatch.setattr(settings, "account_key_hashes", {})
    # Starlette's in-process transport supplies a synthetic peer, not a socket.
    monkeypatch.setattr("app.api.security._LOCAL_CLIENTS", {"127.0.0.1", "::1", "testclient"})
    monkeypatch.setattr(settings, "rate_limit_per_minute", 0)
    from app.api.security import limiter

    limiter.reset()

    # Never let a test load the real CodeBERT checkpoint from data/: it is
    # slow, needs ~0.5 GB, and could compete with a training run. Point the
    # scorer at paths that do not exist and give each test a fresh one; ML
    # tests install a fake model with ml_service.set_scorer().
    from app.services import ml_service

    monkeypatch.setattr(settings, "ml_checkpoint_path", str(tmp_path / "no_model.pt"))
    monkeypatch.setattr(settings, "ml_policy_path", str(tmp_path / "no_policy.json"))
    previous = ml_service.set_scorer(ml_service.MLScorer())
    yield
    ml_service.set_scorer(previous)


@pytest.fixture
def local_scan_doubles(monkeypatch):
    """Keep test-only parser and predictor doubles in the process that created them."""
    from app.api import analyze, analyze_file, analyze_repository

    async def run(operation, *args, repository=False):
        return operation(*args)

    for module in (analyze, analyze_file, analyze_repository):
        monkeypatch.setattr(module, "run_scan", run)


@pytest.fixture
def synthetic_training_workspace(tmp_path, monkeypatch):
    """Isolate synthetic launcher tests from the installed release manifest."""
    from backend.ml.training import freeze

    monkeypatch.setattr(freeze, "MANIFEST", tmp_path / "releases/v1.0/manifest.json")
