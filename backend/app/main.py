from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.analyses import router as analyses_router
from app.api.analyze import router as analyze_router
from app.api.analyze_file import router as analyze_file_router
from app.api.analyze_repository import router as analyze_repository_router
from app.api.health import router as health_router
from app.api.languages import router as languages_router
from app.api.security import rate_limit, require_api_key
from app.config import settings

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    debug=settings.debug,
    description="AI-powered source-code vulnerability detection platform.",
)

# The frontend sends no cookies, so credentials are never allowed: that also
# keeps a mistaken CORS_ALLOW_ORIGINS=* from exposing an authenticated API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
    # Report downloads read the filename from this header.
    expose_headers=["Content-Disposition"],
)

# /health stays open for load balancers; everything else needs the API key
# when one is configured, and the analyze endpoints are rate limited.
protected = [Depends(require_api_key)]
limited = [Depends(require_api_key), Depends(rate_limit)]

app.include_router(health_router)
app.include_router(languages_router, dependencies=protected)
app.include_router(analyze_router, dependencies=limited)
app.include_router(analyze_file_router, dependencies=limited)
app.include_router(analyze_repository_router, dependencies=limited)
app.include_router(analyses_router, dependencies=protected)

@app.get("/")
async def root():
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "status": "running",
    }


def mount_frontend(application: FastAPI, directory: str | None) -> bool:
    """Serve the static frontend at /ui/ when `directory` is set.

    Mounted after every API route, under its own prefix, so a page can never
    shadow an endpoint. Returns whether anything was mounted.
    """

    if not directory:
        return False
    path = Path(directory)
    if not (path / "index.html").is_file():
        raise RuntimeError(f"SERVE_FRONTEND={directory!r} has no index.html")
    application.mount("/ui", StaticFiles(directory=path, html=True), name="ui")
    return True


mount_frontend(app, settings.serve_frontend)
