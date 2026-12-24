"""
POST /analyze/repository

Analyze every supported source file in an uploaded ZIP archive.

Safety rules
------------
* The archive is **never extracted to disk** and nothing in it is executed.
  Members are read into memory one at a time, so path traversal ("zip-slip")
  has nothing to write to. Member names are still normalised before being
  echoed back, and names containing `..` or an absolute root are skipped.
* Every limit is enforced on *decompressed* bytes as they are read, not on the
  sizes the archive claims in its headers, because those headers are
  attacker-controlled (the classic zip-bomb vector).
* Limits: archive size, number of files analyzed, per-file size, and total
  decompressed bytes. Hitting the file-count or total-bytes cap stops the scan
  and is reported as `truncated: true` rather than silently returning a partial
  result as if it were complete.
* Symlinks, directories, vendored/generated trees and non-UTF-8 files are
  skipped and counted, with a reason, so the response accounts for every
  member of the archive.
"""

from __future__ import annotations

import io
import logging
import stat
import time
import zipfile
import zlib
from pathlib import PurePosixPath
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.api.scan_runtime import run_scan
from app.config import settings
from app.language_registry import EXTENSION_TO_LANGUAGE, ml_eligible
from app.services.analyzer import analyze_code
from app.services.ml_service import score_code
from app.services.result_service import build_response, persist
from app.services.risk_service import calculate_security_risk

router = APIRouter(tags=["Analysis"])
logger = logging.getLogger("codesentinel.repository")

# Directories that hold third-party or generated code. Scanning them would
# report other people's vulnerabilities as the user's and dominate the result.
SKIPPED_DIRECTORIES = {
    ".git", ".hg", ".svn", "node_modules", "vendor", "third_party",
    "__pycache__", ".venv", "venv", "env", "build", "dist", "target", ".idea",
    ".vscode",
}


def _skip_reason(name: str) -> str | None:
    path = PurePosixPath(name.replace("\\", "/"))

    if path.is_absolute() or ".." in path.parts or ":" in name or not name.isprintable():
        return "unsafe_path"
    if any(part in SKIPPED_DIRECTORIES for part in path.parts[:-1]):
        return "vendored_directory"
    if path.suffix.lower() not in EXTENSION_TO_LANGUAGE:
        return "unsupported_extension"
    return None


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    return stat.S_ISLNK(info.external_attr >> 16)


def _read_capped(archive: zipfile.ZipFile, info: zipfile.ZipInfo, cap: int) -> bytes | None:
    """Read at most `cap` decompressed bytes; None if the member is larger."""

    with archive.open(info) as handle:
        data = handle.read(cap + 1)
    return None if len(data) > cap else data


@router.post("/analyze/repository")
async def analyze_repository(file: UploadFile = File(...)):  # noqa: B008
    raw = await file.read(settings.max_archive_bytes + 1)

    if len(raw) > settings.max_archive_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Archive exceeds the {settings.max_archive_bytes} byte limit.",
        )
    if not raw:
        raise HTTPException(status_code=400, detail="Archive is empty.")

    response = await run_scan(_scan_archive, raw, file.filename, repository=True)
    if response.get("stored") is False:
        return response
    return await run_in_threadpool(persist, response, kind="repository")


def _scan_archive(raw, filename):
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
    except (zipfile.BadZipFile, UnicodeDecodeError):
        raise HTTPException(
            status_code=400, detail="Upload is not a valid ZIP archive."
        ) from None

    files: list[dict] = []
    skipped: dict[str, int] = {}
    all_findings: list[dict] = []
    total_bytes = 0
    unreadable_bytes = 0
    truncated = False

    def skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    # Model scores for compatible files, within a total time budget so a large
    # archive cannot hold the request for minutes. Files left when the
    # budget runs out are counted, not silently dropped.
    ml_summary = {
        "available": False, "reason": "no compatible files scored",
        "files_scored": 0, "files_flagged": 0, "files_skipped_for_time": 0, "files_without_graph": 0,
        "functions_scored": 0, "functions_unscored": 0, "functions_limited": 0,
        "budget_seconds": settings.ml_repository_seconds, "threshold": None,
    }
    ml_spent = 0.0
    ml_broken = False

    with archive:
        if len(archive.infolist()) > settings.max_archive_entries:
            raise HTTPException(413, "Archive contains too many entries.")
        for info in archive.infolist():
            if info.is_dir():
                continue
            if _is_symlink(info):
                skip("symlink")
                continue

            reason = _skip_reason(info.orig_filename)
            if reason:
                skip(reason)
                continue

            if len(files) >= settings.max_repository_files:
                truncated = True
                skip("file_limit_reached")
                continue

            remaining = settings.max_repository_total_bytes - total_bytes - unreadable_bytes
            cap = min(settings.max_upload_bytes, remaining)
            if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                skip("unreadable")
                continue
            try:
                data = None if info.file_size > cap else _read_capped(archive, info, cap)
            except (zipfile.BadZipFile, NotImplementedError, RuntimeError, OSError, zlib.error, EOFError):
                # Encrypted, corrupt, or an unsupported compression method.
                unreadable_bytes += info.file_size
                skip("unreadable")
                continue

            if data is None:
                if cap < settings.max_upload_bytes:
                    truncated = True
                    skip("total_size_limit_reached")
                else:
                    skip("file_too_large")
                continue

            total_bytes += len(data)

            if not data.strip():
                skip("empty")
                continue
            try:
                code = data.decode("utf-8")
            except UnicodeDecodeError:
                skip("not_utf8")
                continue
            if "\x00" in code:
                skip("binary")
                continue

            path = PurePosixPath(info.filename.replace("\\", "/")).as_posix()
            language = EXTENSION_TO_LANGUAGE[PurePosixPath(path).suffix.lower()]

            try:
                result = build_response(analyze_code(code=code, language=language), path)
            except Exception as error:  # noqa: BLE001
                logger.exception("analysis of %s failed", path)
                files.append(
                    {"path": path, "language": language,
                     # Exception text can carry internals: shown only in debug.
                     "error": (str(error) if settings.debug else None) or "analysis failed (see server log)",
                     "vulnerabilities": [], "security_risk": None,
                     "total_findings": 0}
                )
                continue

            ml_prediction = None
            ml_reason = ml_summary["reason"] if ml_broken and ml_eligible(language) else None
            if ml_eligible(language) and not ml_broken:
                if ml_spent >= settings.ml_repository_seconds:
                    ml_summary["files_skipped_for_time"] += 1
                    ml_reason = "Repository scoring time budget exhausted"
                else:
                    started = time.perf_counter()
                    ml_prediction = score_code(code, language)
                    ml_spent += time.perf_counter() - started
                    ml_summary["functions_unscored"] += len(ml_prediction.get("unscored", []))
                    ml_summary["functions_limited"] += ml_prediction.get("functions_limited", 0)
                    if ml_prediction["available"]:
                        ml_summary.update(available=True, reason=None,
                                          model=ml_prediction.get("model"),
                                          threshold=ml_prediction["threshold"])
                        ml_summary["functions_scored"] += len(ml_prediction["functions"])
                        ml_summary["files_scored"] += 1
                        ml_summary["files_flagged"] += bool(ml_prediction["flagged"])
                    elif ml_prediction.get("unsupported_language"):
                        ml_reason = ml_prediction["reason"]
                        ml_prediction = None
                    elif ml_prediction.get("functions_skipped"):
                        # Graph coverage is file-specific. Continue with the next file.
                        ml_summary["files_without_graph"] += 1
                    else:
                        # Same reason for every file (no checkpoint, no torch):
                        # stop asking, report it once.
                        ml_broken = True
                        ml_reason = ml_summary["reason"] = ml_prediction["reason"]
                        ml_prediction = None

            if not ml_summary["available"] and not ml_broken and ml_eligible(language):
                ml_summary["reason"] = (ml_prediction or {}).get("reason") or ml_reason

            for finding in result["vulnerabilities"]:
                all_findings.append({**finding, "file": path})

            files.append(
                {
                    "path": path,
                    "language": language,
                    "security_risk": result["security_risk"],
                    "total_findings": result["vulnerability_summary"]["total"],
                    "vulnerabilities": result["vulnerabilities"],
                    "error": None,
                    "ml_prediction": ml_prediction,
                    "ml_reason": ml_reason,
                    "capabilities": result.get("capabilities"),
                }
            )

    if not files:
        raise HTTPException(
            status_code=400,
            detail=(
                "The archive contains no analyzable source files. Supported "
                f"extensions: {', '.join(sorted(EXTENSION_TO_LANGUAGE))}."
            ),
        )

    # Aggregate risk uses the same scorer as a single file over every finding,
    # so one HIGH finding costs the same wherever it appears. Because penalties
    # accumulate, large repositories fall toward 0; `average_file_score` is
    # reported alongside for a size-independent view.
    security_risk = calculate_security_risk(all_findings)
    scored = [f["security_risk"]["security_score"] for f in files if f["security_risk"]]
    languages = sorted({f["language"] for f in files})

    response = {
        "analysis_id": str(uuid4()),
        "kind": "repository",
        "filename": PurePosixPath((filename or "repository.zip").replace("\\", "/")).name,
        "language": languages[0] if len(languages) == 1 else "multi",
        "languages": languages,
        "security_risk": security_risk if scored else None,
        "average_file_score": round(sum(scored) / len(scored), 1) if scored else None,
        "vulnerability_summary": {
            "total": len(all_findings),
            "severity_counts": security_risk["severity_counts"],
            "files_analyzed": len(scored),
            "files_with_findings": sum(1 for f in files if f["total_findings"]),
            "files_failed": sum(1 for f in files if f["error"]),
        },
        "vulnerabilities": all_findings,
        "files": sorted(files, key=lambda f: (-f["total_findings"], f["path"])),
        "skipped": skipped,
        "truncated": truncated,
        "bytes_analyzed": total_bytes,
        "ml_summary": ml_summary,
    }

    if not scored:
        # Preserve per-file diagnostics without recording a fictitious perfect score.
        return {**response, "stored": False}
    return response
