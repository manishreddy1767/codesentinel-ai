from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.analyses import router as analyses_router
from app.api.analyze import router as analyze_router
from app.api.analyze_file import router as analyze_file_router
from app.api.analyze_repository import router as analyze_repository_router
from app.api.health import router as health_router
from app.api.languages import router as languages_router
from app.config import settings

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    debug=settings.debug,
    description="AI-powered source-code vulnerability detection platform.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(languages_router)
app.include_router(analyze_router)
app.include_router(analyze_file_router)
app.include_router(analyze_repository_router)
app.include_router(analyses_router)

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
