from contextlib import asynccontextmanager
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
from app.api.scan_runtime import close_workers
from app.api.security import AnalysisIngress, require_api_key
from app.config import settings


@asynccontextmanager
async def lifespan(application):
    try:
        yield
    finally:
        close_workers()


app = FastAPI(
    lifespan=lifespan,
    title=settings.app_name,
    version=settings.app_version,
    debug=settings.debug,
    description="AI-powered source-code vulnerability detection platform.",
)

app.add_middleware(AnalysisIngress)
# Allow only explicit browser origins, even if a wildcard is configured.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin for origin in settings.cors_origin_list if origin != "*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
    # Report downloads read the filename from this header.
    expose_headers=["Content-Disposition"],
)

# /health stays open for load balancers; everything else needs the API key
# when one is configured, and the analyze endpoints are rate limited.
protected = [Depends(require_api_key)]

app.include_router(health_router)
app.include_router(languages_router, dependencies=protected)
app.include_router(analyze_router, dependencies=protected)
app.include_router(analyze_file_router, dependencies=protected)
app.include_router(analyze_repository_router, dependencies=protected)
app.include_router(analyses_router, dependencies=protected)

@app.get("/")
async def root():
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "status": "running",
    }


class FrontendFiles(StaticFiles):
    """Expose only UI assets, even when the configured directory contains other files."""

    async def get_response(self, path, scope):
        from starlette.exceptions import HTTPException

        if path not in (".", "") and Path(path).suffix.lower() not in {
            ".html", ".css", ".js", ".png", ".svg", ".ico", ".woff", ".woff2",
        }:
            raise HTTPException(404)
        response = await super().get_response(path, scope)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "connect-src 'self' http: https:; object-src 'none'; base-uri 'none'; "
            "frame-ancestors 'none'; form-action 'self'"
        )
        return response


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
    application.mount("/ui", FrontendFiles(directory=path, html=True), name="ui")
    return True


mount_frontend(app, settings.serve_frontend)
