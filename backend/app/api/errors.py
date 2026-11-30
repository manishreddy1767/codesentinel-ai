"""
One place that turns an unexpected analyzer failure into an HTTP 500.

The exception text can carry file paths, library internals or fragments of
the submitted code, so it is shown to the client only when `DEBUG=true`. In
every case the full traceback goes to the server log, under an id that the
client also receives, so a user's report can be matched to the log line.
"""

from __future__ import annotations

import logging
from uuid import uuid4

from fastapi import HTTPException

from app.config import settings

logger = logging.getLogger("codesentinel.errors")


def internal_error(error: Exception, context: str) -> HTTPException:
    error_id = uuid4().hex[:12]
    logger.exception("%s failed (error id %s)", context, error_id, exc_info=error)

    if settings.debug:
        detail = f"{context} failed: {type(error).__name__}: {error} (error id {error_id})"
    else:
        detail = f"{context} failed due to an internal error (error id {error_id})."

    return HTTPException(status_code=500, detail=detail)
