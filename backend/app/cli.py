"""
CodeSentinel-AI command-line scanner.

    codesentinel scan PATH [PATH ...] [--format text|json|sarif|markdown]
                      [--output FILE] [--fail-on SEVERITY] [--min-severity SEVERITY]
                      [--language LANG] [--ml]
    codesentinel languages
    codesentinel --version

Suppressing a finding: put `codesentinel: ignore` in a comment on the
flagged line (for code that was reviewed and is safe). Suppressed findings
are counted in the summary, never silently dropped. `--exclude GLOB`
(repeatable) skips matching paths.

PATH may be a source file, a directory (walked recursively) or a .zip
archive. The same analyzer, language registry, skip rules and size limits as
the API are used, so a scan here reports what an upload would. Nothing is
stored and nothing scanned is executed.

Exit codes
    0  scan finished; no finding at or above --fail-on (or --fail-on not set)
    1  at least one finding at or above --fail-on
    2  usage error, or nothing that could be analyzed
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import stat
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from app.config import settings
from app.language_registry import (
    EXTENSION_TO_LANGUAGE,
    LANGUAGES,
    SUPPORTED_LANGUAGES,
    analysis_capabilities,
    language_for_path,
    normalize_language,
)

SEVERITIES = ["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
SEVERITY_RANK = {name: rank for rank, name in enumerate(SEVERITIES)}

SUPPRESS_MARKER = "codesentinel: ignore"

# Directories holding third-party or generated code (same list as the API).
SKIPPED_DIRECTORIES = {
    ".git", ".hg", ".svn", "node_modules", "vendor", "third_party",
    "__pycache__", ".venv", "venv", "env", "build", "dist", "target", ".idea",
    ".vscode",
}

SARIF_LEVEL = {"CRITICAL": "error", "HIGH": "error", "MEDIUM": "warning", "LOW": "note", "INFO": "note"}
# GitHub code scanning reads this property to rank alerts (0.0 - 10.0).
SECURITY_SEVERITY = {"CRITICAL": "9.5", "HIGH": "8.0", "MEDIUM": "5.5", "LOW": "3.0", "INFO": "1.0"}


@dataclass
class ScanResult:
    files: list[dict] = field(default_factory=list)
    findings: list[dict] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)
    suppressed: int = 0

    def skip(self, reason: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1


# ----------------------------------------------------------------------
# Collecting source files
# ----------------------------------------------------------------------


def _language_for(path: str, override: str | None) -> str | None:
    if override:
        return override
    return language_for_path(PurePosixPath(path).suffix)


def _display_path(path: Path) -> str:
    """Relative to the working directory when inside it (so SARIF paths match
    the repository being scanned in CI), absolute otherwise."""

    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _iter_directory(root: Path, result: ScanResult):
    for current, directories, files in os.walk(root, followlinks=False):
        directories[:] = sorted(d for d in directories if d not in SKIPPED_DIRECTORIES)
        for name in sorted(files):
            path = Path(current) / name
            if path.is_symlink():
                result.skip("symlink")
                continue
            if path.suffix.lower() not in EXTENSION_TO_LANGUAGE:
                result.skip("unsupported_extension")
                continue
            yield _display_path(path), path


def _iter_zip(archive_path: Path, result: ScanResult):
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = PurePosixPath(info.filename.replace("\\", "/"))
            if name.is_absolute() or ".." in name.parts:
                result.skip("unsafe_path")
                continue
            if stat.S_ISLNK(info.external_attr >> 16):
                result.skip("symlink")
                continue
            if any(part in SKIPPED_DIRECTORIES for part in name.parts[:-1]):
                result.skip("vendored_directory")
                continue
            if name.suffix.lower() not in EXTENSION_TO_LANGUAGE:
                result.skip("unsupported_extension")
                continue
            if info.file_size > settings.max_upload_bytes:
                result.skip("too_large")
                continue
            with archive.open(info) as handle:
                data = handle.read(settings.max_upload_bytes + 1)
            if len(data) > settings.max_upload_bytes:
                result.skip("too_large")
                continue
            yield f"{archive_path.name}/{name.as_posix()}", data


def collect(paths: list[str], language: str | None, result: ScanResult):
    """Yield (display path, language, source text) for every file to scan."""

    for raw in paths:
        target = Path(raw)
        if not target.exists():
            raise FileNotFoundError(raw)

        if target.is_file() and target.suffix.lower() == ".zip":
            entries = ((name, data) for name, data in _iter_zip(target, result))
        elif target.is_dir():
            entries = ((name, path) for name, path in _iter_directory(target, result))
        else:
            entries = iter([(_display_path(target), target)])

        for name, source in entries:
            if isinstance(source, Path):
                if source.stat().st_size > settings.max_upload_bytes:
                    result.skip("too_large")
                    continue
                data = source.read_bytes()
            else:
                data = source

            file_language = _language_for(name, language)
            if file_language is None:
                result.skip("unsupported_extension")
                continue
            if not data.strip():
                result.skip("empty")
                continue
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                result.skip("not_utf8")
                continue
            yield name, file_language, text


# ----------------------------------------------------------------------
# Scanning
# ----------------------------------------------------------------------


def _excluded(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def scan(
    paths: list[str],
    *,
    language: str | None = None,
    with_ml: bool = False,
    exclude: list[str] | None = None,
) -> ScanResult:
    from app.services.analyzer import analyze_code, comments
    from app.services.risk_service import calculate_security_risk

    result = ScanResult()
    for name, file_language, text in collect(paths, language, result):
        if exclude and _excluded(name, exclude):
            result.skip("excluded")
            continue
        entry = {"path": name, "language": file_language, "error": None}
        try:
            analysis = analyze_code(code=text, language=file_language)
        except Exception as error:  # noqa: BLE001
            entry.update(error=f"{type(error).__name__}: {error}", findings=0, security_risk=None)
            result.files.append(entry)
            continue

        ignored = {
            node["start_line"] + offset
            for node in comments(analysis["cpg"])
            for offset, comment in enumerate(node["text"].splitlines())
            if SUPPRESS_MARKER in comment
        }
        findings = []
        for finding in analysis["vulnerabilities"]:
            line = finding.get("line")
            if line in ignored:
                result.suppressed += 1
                continue
            # Linked nodes can contain an entire function, including secrets.
            nodes = [{k: v for k, v in node.items() if k != "text"} for node in finding.get("cpg_nodes", [])]
            findings.append({**finding, "file": name, "cpg_nodes": nodes})
        entry.update(findings=len(findings), security_risk=calculate_security_risk(findings))
        entry["capabilities"] = analysis.get("capabilities")
        if with_ml:
            from app.services.ml_service import score_code

            entry["ml_prediction"] = score_code(text, file_language)
        result.files.append(entry)
        result.findings.extend(findings)
    return result


def _at_least(severity: str | None, threshold: str) -> bool:
    return SEVERITY_RANK.get(str(severity or "INFO").upper(), 0) >= SEVERITY_RANK[threshold]


# ----------------------------------------------------------------------
# Output formats
# ----------------------------------------------------------------------


def _sorted(findings):
    return sorted(findings, key=lambda f: (-SEVERITY_RANK.get(str(f.get("severity", "INFO")).upper(), 0),
                                           f.get("file", ""), f.get("line") or 0))


def render_text(result: ScanResult) -> str:
    lines = []
    notes = set()
    for entry in result.files:
        if prediction := entry.get("ml_prediction"):
            if prediction["available"]:
                name = prediction["model"].get("name", "CodeBERT")
                lines.append(f"{entry['path']}  ML max {prediction['max_score']:.6f}  "
                             f"{name}  threshold {prediction['threshold']}  "
                             f"{prediction['flagged_count']} flagged, {prediction['functions_skipped']} skipped")
                for fn in prediction["functions"]:
                    status = "review" if fn["flagged"] else "below threshold"
                    lines.append(f"  function {fn['name'] or '(unnamed)'} L{fn['start_line']}-{fn['end_line']}  "
                                 f"{fn['score']:.6f}  margin {fn['threshold_margin']:+.6f}  {status}"
                                 + ("  truncated" if fn["truncated"] else ""))
                notes.add(prediction["note"])
            else:
                lines.append(f"{entry['path']}  ML unavailable ({prediction['reason']})")
            for fn in prediction.get("unscored", []):
                lines.append(f"  unscored {fn['name'] or '(snippet)'} L{fn['start_line']}-{fn['end_line']}  "
                             f"{fn['reason']}")
    lines.extend(sorted(notes))
    if lines:
        lines.append("Static findings")
    for f in _sorted(result.findings):
        location = f"{f['file']}:{f.get('line') or '?'}"
        lines.append(f"{location}  {str(f.get('severity', '')).upper():8} {f.get('cwe') or '-':8} "
                     f"{f.get('title') or f.get('type')}")
    counts = {s: 0 for s in reversed(SEVERITIES)}
    for f in result.findings:
        counts[str(f.get("severity", "INFO")).upper()] = counts.get(str(f.get("severity", "INFO")).upper(), 0) + 1
    summary = ", ".join(f"{n} {s.lower()}" for s, n in counts.items() if n)
    failed = sum(1 for f in result.files if f["error"])
    lines.append("")
    lines.append(f"{len(result.files) - failed} file(s) scanned, {len(result.findings)} finding(s)"
                 + (f" ({summary})" if summary else "")
                 + (f", {failed} file(s) failed" if failed else ""))
    if result.suppressed:
        lines.append(f"suppressed by `{SUPPRESS_MARKER}` comments: {result.suppressed}")
    if result.skipped:
        lines.append("skipped: " + ", ".join(f"{k} {v}" for k, v in sorted(result.skipped.items())))
    return "\n".join(lines) + "\n"


def render_json(result: ScanResult) -> str:
    return json.dumps(
        {"files": result.files, "findings": _sorted(result.findings), "skipped": result.skipped,
         "suppressed": result.suppressed},
        indent=2, default=str,
    ) + "\n"


def _rule_id(finding: dict) -> str:
    return finding.get("cwe") or f"{finding.get('type', 'FINDING')}/{finding.get('function', 'unknown')}"


def render_sarif(result: ScanResult) -> str:
    """SARIF 2.1.0, as read by GitHub code scanning and most CI tools."""

    rules, results = {}, []
    for f in _sorted(result.findings):
        rule_id = _rule_id(f)
        severity = str(f.get("severity", "MEDIUM")).upper()
        rule = rules.setdefault(rule_id, {
            "id": rule_id,
            "name": (f.get("cwe") or rule_id).replace("-", "").replace("/", "_"),
            "shortDescription": {"text": f.get("title") or rule_id},
            "fullDescription": {"text": f.get("description") or f.get("title") or rule_id},
            "help": {"text": f.get("recommendation") or "Review this code."},
            "properties": {"tags": ["security"] + ([f["cwe"]] if f.get("cwe") else []),
                           "security-severity": SECURITY_SEVERITY.get(severity, "5.5")},
        })
        # A rule is as severe as its worst finding.
        if float(SECURITY_SEVERITY.get(severity, "5.5")) > float(rule["properties"]["security-severity"]):
            rule["properties"]["security-severity"] = SECURITY_SEVERITY[severity]

        message = f.get("title") or rule_id
        if f.get("description"):
            message = f"{message}: {f['description']}"
        results.append({
            "ruleId": rule_id,
            "level": SARIF_LEVEL.get(severity, "warning"),
            "message": {"text": message},
            "locations": [{
                "physicalLocation": {
                    "artifactLocation": {"uri": f["file"]},
                    "region": {"startLine": max(1, int(f.get("line") or 1))},
                }
            }],
            "properties": {"severity": severity, "confidence": f.get("confidence"),
                           "type": f.get("type")},
        })

    from app.config import settings as app_settings

    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [{
            "tool": {"driver": {
                "name": "CodeSentinel-AI",
                "version": app_settings.app_version,
                "informationUri": "https://github.com/manishreddy1767/codesentinel-ai",
                "rules": list(rules.values()),
            }},
            "results": results,
        }],
    }
    failures = [f["path"] for f in result.files if f.get("error")]
    if failures:
        sarif["runs"][0]["invocations"] = [{
            "executionSuccessful": False,
            "toolExecutionNotifications": [
                {"level": "error", "message": {"text": f"Analysis failed for {path}"}} for path in failures
            ],
        }]
    reviews = [{"path": f["path"], "prediction": f["ml_prediction"]} for f in result.files if f.get("ml_prediction")]
    if reviews:
        # Keep ML outside localized SARIF results and CI severity gates.
        sarif["runs"][0]["properties"] = {"functionReviews": reviews}
    return json.dumps(sarif, indent=2) + "\n"


def render_markdown(result: ScanResult, title: str) -> str:
    from app.services.report_service import render_markdown as markdown_report
    from app.services.risk_service import calculate_security_risk

    risk = calculate_security_risk(result.findings)
    languages = sorted({f["language"] for f in result.files})
    document = {
        "analysis_id": "cli",
        "kind": "repository",
        "filename": title,
        "languages": languages,
        "language": languages[0] if len(languages) == 1 else "multi",
        "security_risk": risk,
        "vulnerability_summary": {
            "total": len(result.findings),
            "files_analyzed": len(result.files),
            "files_with_findings": sum(1 for f in result.files if f.get("findings")),
        },
        "vulnerabilities": result.findings,
        "files": result.files,
        "skipped": result.skipped,
    }
    return markdown_report(document)


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="codesentinel",
        description="Scan source code for vulnerabilities (13 languages).",
    )
    parser.add_argument("--version", action="version", version=f"codesentinel {settings.app_version}")
    commands = parser.add_subparsers(dest="command", required=True)

    scan_cmd = commands.add_parser("scan", help="scan files, directories or .zip archives")
    scan_cmd.add_argument("paths", nargs="+", metavar="PATH")
    scan_cmd.add_argument("--format", choices=["text", "json", "sarif", "markdown"], default="text")
    scan_cmd.add_argument("--output", "-o", type=Path, help="write the report here instead of stdout")
    scan_cmd.add_argument("--fail-on", type=str.upper, choices=SEVERITIES[1:],
                          help="exit 1 if any finding is at or above this severity")
    scan_cmd.add_argument("--min-severity", type=str.upper, choices=SEVERITIES, default="INFO",
                          help="report only findings at or above this severity")
    scan_cmd.add_argument("--language", help="force a language (otherwise chosen by extension)")
    scan_cmd.add_argument("--exclude", action="append", default=[], metavar="GLOB",
                          help="skip paths matching this glob (repeatable), e.g. 'tests/*'")
    scan_cmd.add_argument("--ml", action="store_true",
                          help="add optional C/C++ function scores using the configured model")

    commands.add_parser("languages", help="list supported languages and extensions")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    if args.command == "languages":
        for spec in LANGUAGES.values():
            policy = analysis_capabilities(spec.id)["ml_policy"]
            print(f"{spec.id:11} {spec.label:11} {' '.join(spec.extensions)}  ML={policy}")
        return 0

    language = None
    if args.language:
        language = normalize_language(args.language)
        if language not in SUPPORTED_LANGUAGES:
            print(f"codesentinel: unsupported language {args.language!r}; "
                  f"see `codesentinel languages`", file=sys.stderr)
            return 2

    try:
        result = scan(args.paths, language=language, with_ml=args.ml, exclude=args.exclude)
    except FileNotFoundError as error:
        print(f"codesentinel: no such file or directory: {error}", file=sys.stderr)
        return 2
    except zipfile.BadZipFile as error:
        print(f"codesentinel: not a valid zip archive: {error}", file=sys.stderr)
        return 2

    if not result.files:
        print("codesentinel: nothing to analyze (no supported source files found)", file=sys.stderr)
        return 2

    gate = list(result.findings)
    result.findings = [f for f in result.findings if _at_least(f.get("severity"), args.min_severity)]

    title = ", ".join(args.paths)
    output = {
        "text": lambda: render_text(result),
        "json": lambda: render_json(result),
        "sarif": lambda: render_sarif(result),
        "markdown": lambda: render_markdown(result, title),
    }[args.format]()

    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output)

    if all(entry["error"] for entry in result.files):
        return 2
    # The gate looks at every finding, not only the ones shown.
    if args.fail_on and any(_at_least(f.get("severity"), args.fail_on) for f in gate):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
