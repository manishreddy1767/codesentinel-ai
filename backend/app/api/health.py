"""
GET /health

Liveness plus the two dependencies analysis actually needs: the tree-sitter
grammars and the analysis store. Status is "ok" only when both work, and
"degraded" otherwise. The endpoint still returns 200 when degraded, because
analysis itself keeps working without storage (results come back with
`stored: false`), so a load balancer should not take the service out.
"""

from fastapi import APIRouter

from app.api.languages import _parser_available
from app.api.scan_runtime import worker_status
from app.config import settings
from app.language_registry import SUPPORTED_LANGUAGES
from app.services.ml_service import ml_status
from app.services.storage_service import get_store

router = APIRouter(tags=["Health"])


def _storage_ok() -> bool:
    try:
        get_store().stats()
        return True
    except Exception:  # noqa: BLE001
        return False


@router.get("/health")
def health_check():
    parsers = {name: _parser_available(name) for name in sorted(SUPPORTED_LANGUAGES)}
    storage = _storage_ok()
    healthy = storage and all(parsers.values())

    return {
        "status": "ok" if healthy else "degraded",
        "service": settings.app_name,
        "version": settings.app_version,
        "checks": {
            "storage": "ok" if storage else "unavailable",
            "parsers": parsers,
            # Informational only: the model is optional, so its absence
            # never makes the service "degraded".
            "ml_model": worker_status() or ml_status(),
        },
    }
