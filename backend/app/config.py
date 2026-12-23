import json
import re
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "CodeSentinel-AI"
    app_version: str = "1.0.0"
    # Off by default: when on, error responses include exception text and
    # FastAPI returns tracebacks. Enable only locally, with DEBUG=true.
    debug: bool = False

    # Origins allowed to call the API from a browser.
    #
    # 5500 is the VS Code Live Server default and is what the static frontend
    # in `frontend/` is served from during development. 3000 and 5173 cover
    # Create-React-App and Vite if the frontend is ever rebuilt on a bundler.
    # Both `localhost` and `127.0.0.1` are listed because browsers treat them
    # as different origins, and which one appears depends on how the developer
    # opened the page.
    #
    # Override in .env with a comma-separated list, e.g.
    #   CORS_ALLOW_ORIGINS=http://localhost:5500,https://example.com
    cors_allow_origins: str = (
        "http://localhost:5500,http://127.0.0.1:5500,"
        "http://localhost:3000,http://127.0.0.1:3000,"
        "http://localhost:5173,http://127.0.0.1:5173"
    )

    # Hard ceiling for uploaded files, enforced before the body is read into
    # the analyzer. The request schema caps `code` at 1 MB; this keeps the file
    # endpoint consistent with it.
    max_upload_bytes: int = 1_000_000
    max_concurrent_scans: int = 2
    analysis_timeout_seconds: float = 180.0
    repository_timeout_seconds: float = 290.0

    @field_validator("max_concurrent_scans", "analysis_timeout_seconds", "repository_timeout_seconds",
                     "max_upload_bytes", "max_archive_bytes", "max_archive_entries",
                     "max_repository_files", "max_repository_total_bytes")
    @classmethod
    def positive_limit(cls, value):
        if not 0 < value < float("inf"):
            raise ValueError("Resource limits must be finite and positive")
        return value

    # Repository (ZIP) analysis limits. All are checked against decompressed
    # bytes actually read, never against sizes declared in the archive.
    max_archive_bytes: int = 20_000_000
    max_archive_entries: int = 10_000
    max_repository_files: int = 500
    max_repository_total_bytes: int = 50_000_000

    # SQLite file holding stored analyses. Defaults to the gitignored
    # repository-level `data/` directory so results never get committed.
    # Override with DATABASE_PATH in .env.
    database_path: str = str(
        Path(__file__).resolve().parents[2] / "data" / "codesentinel.db"
    )

    # Hosted deployments (app/api/security.py). Both off by default.
    # API_KEY: require `X-API-Key` on every route except /health.
    # RATE_LIMIT_PER_MINUTE: analyses per client IP per minute; 0 = unlimited.
    api_key: str | None = None
    account_key_hashes: Annotated[dict[str, str], NoDecode] = Field(
        default_factory=dict, validate_default=False, repr=False
    )

    @field_validator("account_key_hashes", mode="before")
    @classmethod
    def parse_accounts(cls, value):
        # Settings sources otherwise discard JSON null as if the key were absent.
        return json.loads(value) if isinstance(value, str) else value

    @field_validator("account_key_hashes")
    @classmethod
    def validate_accounts(cls, accounts):
        if not accounts or len(set(accounts.values())) != len(accounts):
            raise ValueError("Configure distinct account token digests")
        for account, digest in accounts.items():
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", account) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Invalid account ID or SHA-256 token digest")
        return accounts
    rate_limit_per_minute: int = 0

    # Directory of the static frontend to serve at /ui/ from this same
    # process (set in the Docker image). Unset: the API serves no pages and
    # the frontend is served separately, as in local development.
    serve_frontend: str | None = None

    # C/C++ scoring (app/services/ml_service.py). Relative paths are
    # resolved against the repository root. The model is loaded lazily on the
    # first C/C++ analysis; if anything is missing the API reports the ML
    # section as unavailable and every other part of the analysis still runs.
    ml_enabled: bool = True
    ml_backend: Literal["hybrid", "codebert"] = "hybrid"
    ml_checkpoint_path: str = "artifacts/releases/v1.0/primary/best_codebert.pt"
    ml_policy_path: str = "releases/v1.0/hybrid_policy.json"
    # ML_TOKENIZER_PATH points to a local pretrained tokenizer directory.
    # Otherwise use the checkpoint's tokenizer ID from the Hugging Face cache.
    ml_tokenizer_path: str | None = None
    ml_offline: bool = True

    @field_validator("ml_checkpoint_path", "ml_policy_path")
    @classmethod
    def resolve_ml_path(cls, value: str) -> str:
        # BaseSettings validates defaults and overrides. Leave existence checks
        # to the lazy scorer so deployments without model files still start.
        path = Path(value)
        return value if path.is_absolute() else str(_REPO_ROOT / path)

    ml_device: Literal["auto", "cpu", "cuda"] = "auto"
    ml_max_functions: int = 50
    ml_batch_size: int = 4
    # Total seconds a repository scan may spend on model scores.
    ml_repository_seconds: float = 60.0

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        """`cors_allow_origins` split into the list CORSMiddleware expects."""

        return [
            origin.strip()
            for origin in self.cors_allow_origins.split(",")
            if origin.strip()
        ]


settings = Settings()
