"""
Shape analyzer output into the API response and persist it.

`/analyze`, `/analyze/file` and `/analyze/repository` all return the same
document, so it is built in exactly one place.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import uuid4

from app.services.storage_service import get_store

logger = logging.getLogger("codesentinel.results")


def build_response(
    result: dict[str, Any],
    filename: str | None,
    ml_prediction: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert `analyze_code()` output into the public response document.

    The document is passed through the response schema *here*, not only by
    FastAPI on the way out, so the stored copy is identical to what the client
    received rather than the unfiltered analyzer output.
    """

    from app.schemas.response import AnalyzeResponse

    document = {
        "analysis_id": str(uuid4()),
        "filename": filename,
        "language": result["language"],
        "capabilities": result.get("capabilities"),
        "security_risk": result["security_risk"],
        "vulnerability_summary": result["vulnerability_summary"],
        "vulnerabilities": result["vulnerabilities"],
        "cpg_metadata": result["cpg"]["metadata"],
        "ml_prediction": ml_prediction,
    }

    return AnalyzeResponse.model_validate(document).model_dump(
        exclude={"created_at", "stored"}
    )


def persist(
    response: dict[str, Any],
    *,
    kind: str,
    code: str | None = None,
) -> dict[str, Any]:
    """Store a response; return it with `created_at` and `stored` set.

    A storage failure (read-only disk, locked file) must not discard an
    analysis the user is waiting for, so it is logged and reported in the
    response as `stored: false` rather than raised.
    """

    try:
        saved = get_store().save(response, kind=kind, code=code)
    except Exception:  # noqa: BLE001
        logger.exception("failed to persist analysis %s", response.get("analysis_id"))
        return {**response, "stored": False}

    return {**saved, "stored": True}
