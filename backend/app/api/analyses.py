"""
Stored-analysis endpoints.

    GET    /analyses              paginated history, newest first
    GET    /analyses/stats        aggregate counts for the dashboard
    GET    /analysis/{id}         one stored result, exactly as first returned
    GET    /analysis/{id}/report  downloadable Markdown or JSON report
    DELETE /analysis/{id}         remove a stored result

`/analyses/stats` is declared before any parameterised route so it can never
be captured as an id.
"""

import json

from fastapi import APIRouter, HTTPException, Query, Response

from app.language_registry import SUPPORTED_LANGUAGES, normalize_language
from app.services.report_service import render_markdown
from app.services.storage_service import MAX_PAGE_SIZE, get_store

router = APIRouter(tags=["History"])

RISK_LEVELS = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}


@router.get("/analyses")
def list_analyses(
    limit: int = Query(default=50, ge=1, le=MAX_PAGE_SIZE),
    offset: int = Query(default=0, ge=0),
    language: str | None = Query(default=None),
    risk_level: str | None = Query(default=None),
):
    language = normalize_language(language)
    if language is not None and language != "multi" and language not in SUPPORTED_LANGUAGES:
        raise HTTPException(status_code=400, detail=f"Unknown language {language!r}.")
    if risk_level is not None and risk_level.upper() not in RISK_LEVELS:
        raise HTTPException(
            status_code=400,
            detail=f"risk_level must be one of {', '.join(sorted(RISK_LEVELS))}.",
        )

    return get_store().list(
        limit=limit,
        offset=offset,
        language=language.lower() if language else None,
        risk_level=risk_level,
    )


@router.get("/analyses/stats")
def analysis_stats():
    return get_store().stats()


@router.get("/analysis/{analysis_id}")
def get_analysis(analysis_id: str):
    stored = get_store().get(analysis_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return stored


@router.get("/analysis/{analysis_id}/report")
def analysis_report(
    analysis_id: str,
    format: str = Query(default="markdown", pattern="^(markdown|json)$"),
):
    stored = get_store().get(analysis_id)
    if stored is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")

    short_id = analysis_id[:8]
    if format == "json":
        return Response(
            content=json.dumps(stored, indent=2),
            media_type="application/json",
            headers={
                "Content-Disposition": f'attachment; filename="codesentinel-{short_id}.json"'
            },
        )

    return Response(
        content=render_markdown(stored),
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="codesentinel-{short_id}.md"'
        },
    )


@router.delete("/analysis/{analysis_id}", status_code=204)
def delete_analysis(analysis_id: str):
    if not get_store().delete(analysis_id):
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return Response(status_code=204)
