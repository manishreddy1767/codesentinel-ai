"""
Browser end-to-end tests: the real UI, served by the real API, in a real
browser (Playwright).

Opt-in, because they need a browser:

    pip install playwright pytest-playwright   # or just playwright
    playwright install chromium                # or set PLAYWRIGHT_CHANNEL=msedge
    CODESENTINEL_E2E=1 python -m pytest backend/tests/e2e -q

The server runs as a subprocess with SERVE_FRONTEND set, exactly like the
Docker image, on a free port with a throwaway database.
"""

from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

if os.environ.get("CODESENTINEL_E2E") != "1":
    pytest.skip("set CODESENTINEL_E2E=1 to run browser tests", allow_module_level=True)

sync_api = pytest.importorskip("playwright.sync_api")

ROOT = Path(__file__).resolve().parents[3]
VULN_C = "void f(char *s) {\n  char b[8];\n  strcpy(b, s);\n}\n"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    port = _free_port()
    env = {
        **os.environ,
        "SERVE_FRONTEND": str(ROOT / "frontend"),
        "DATABASE_PATH": str(tmp_path_factory.mktemp("db") / "e2e.db"),
        "DEBUG": "false",
        "ML_ENABLED": "false",
        "API_KEY": "",
        "RATE_LIMIT_PER_MINUTE": "0",
    }
    # Logs go to a file: an unread pipe fills up and blocks the server.
    log = open(tmp_path_factory.mktemp("log") / "server.log", "w+b")  # noqa: SIM115
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT / "backend", env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(f"{base}/health", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        else:
            log.seek(0)
            raise RuntimeError("server did not start:\n" + log.read().decode(errors="replace"))
        yield base
    finally:
        process.terminate()
        process.wait(timeout=10)
        log.close()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        channel = os.environ.get("PLAYWRIGHT_CHANNEL") or None
        instance = playwright.chromium.launch(channel=channel)
        yield instance
        instance.close()


@pytest.fixture
def page(browser):
    context = browser.new_context(accept_downloads=True)
    # Hermetic: only the local test server is reachable. The pages also load
    # Tailwind and fonts from CDNs; a slow network used to stall the "load"
    # event, and styling is not what these tests check.
    def route(route):
        url = route.request.url
        if url.startswith("http://127.0.0.1:"):
            route.continue_()
        elif "cdn.tailwindcss.com" in url:
            # Pages assign tailwind.config inline; a stub keeps that working.
            route.fulfill(content_type="application/javascript", body="window.tailwind = window.tailwind || {};")
        else:
            route.abort()

    context.route("**/*", route)
    page = context.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.errors = errors
    yield page
    context.close()


def _no_script_errors(page):
    # External CDN assets (fonts, Tailwind) may fail offline; our modules may not.
    ours = [e for e in page.errors if "cdn.tailwindcss.com" not in e and "fonts.g" not in e
            and "net::ERR" not in e and "Failed to load resource" not in e]
    assert not ours, ours


def _analyze_via_api(base, code=VULN_C, language="c"):
    request = urllib.request.Request(
        f"{base}/analyze", data=json.dumps({"code": code, "language": language}).encode(),
        headers={"Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(request))


# ----------------------------------------------------------------------


def test_analyze_page_finds_a_vulnerability(server, page):
    page.goto(f"{server}/ui/pages/analyze-code.html")

    language = page.locator("#cs-language")
    sync_api.expect(language.locator("option")).to_have_count(13)
    language.select_option("c")
    editor = page.locator("#cs-code-editor")
    editor.click()
    page.keyboard.press("Control+A")
    page.keyboard.press("Delete")
    editor.fill(VULN_C)
    page.click("#cs-analyze-button")

    results = page.locator("#cs-results")
    sync_api.expect(results).to_contain_text("CWE-120", timeout=20000)
    sync_api.expect(results).to_contain_text("strcpy")
    _no_script_errors(page)


def test_file_upload_is_analyzed(server, page, tmp_path):
    source = tmp_path / "upload.php"
    source.write_text("<?php\nsystem($_GET['c']);\n")
    page.goto(f"{server}/ui/pages/analyze-code.html")
    sync_api.expect(page.locator("#cs-language option")).to_have_count(13)

    page.click("#cs-tab-upload")
    page.set_input_files("#cs-file-input", str(source))
    page.click("#cs-analyze-button")

    sync_api.expect(page.locator("#cs-results")).to_contain_text("CWE-78", timeout=20000)
    _no_script_errors(page)


def test_repository_upload_shows_files(server, page, tmp_path):
    archive = tmp_path / "repo.zip"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("src/a.c", VULN_C)
        z.writestr("web/b.js", "document.write(location.hash);\n")
        z.writestr("node_modules/x.js", "eval(x)\n")
    archive.write_bytes(buffer.getvalue())

    page.goto(f"{server}/ui/pages/repository-analysis.html")
    page.set_input_files("#cs-repo-file", str(archive))
    page.click("#cs-repo-submit")

    results = page.locator("#cs-results")
    sync_api.expect(results).to_contain_text("src/a.c", timeout=30000)
    sync_api.expect(results).to_contain_text("web/b.js")
    sync_api.expect(results).not_to_contain_text("node_modules")
    sync_api.expect(results).to_contain_text("Model scores: not available")
    _no_script_errors(page)


def test_history_lists_filters_and_deletes(server, page):
    stored = _analyze_via_api(server)
    page.on("dialog", lambda dialog: dialog.accept())

    row_selector = f'#cs-results tr[data-analysis-id="{stored["analysis_id"]}"]'

    page.goto(f"{server}/ui/pages/history.html")
    sync_api.expect(page.locator(row_selector)).to_be_visible(timeout=15000)

    language_filter = page.locator("#cs-filters select").first
    sync_api.expect(language_filter.locator("option")).to_have_count(14)  # All + 13
    language_filter.select_option("python")
    sync_api.expect(page.locator(row_selector)).to_have_count(0)
    language_filter.select_option("")
    sync_api.expect(page.locator(row_selector)).to_be_visible()

    page.locator(row_selector).get_by_role("button", name="Delete").click()
    sync_api.expect(page.locator(row_selector)).to_have_count(0, timeout=15000)
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(f"{server}/analysis/{stored['analysis_id']}")
    assert error.value.code == 404
    _no_script_errors(page)


def test_reports_page_downloads_markdown(server, page):
    stored = _analyze_via_api(server)

    page.goto(f"{server}/ui/pages/reports.html")
    row = page.locator(f'#cs-results tr[data-analysis-id="{stored["analysis_id"]}"]')
    sync_api.expect(row).to_be_visible(timeout=15000)
    with page.expect_download() as download_info:
        row.get_by_role("button", name="Markdown").click()

    text = Path(download_info.value.path()).read_text(encoding="utf-8")
    assert text.startswith("# CodeSentinel-AI Security Report")
    assert stored["analysis_id"] in text
    _no_script_errors(page)


def test_settings_connection_panel_tests_the_server(server, page):
    page.goto(f"{server}/ui/pages/settings.html")

    sync_api.expect(page.locator("#cs-base-url")).to_have_value(server)
    page.click("#cs-connection-form button[type=submit]")

    sync_api.expect(page.locator("#cs-connection-status")).to_contain_text("Connected", timeout=15000)
    sync_api.expect(page.locator("#cs-server-status")).to_contain_text("all 13 available")
    _no_script_errors(page)


@pytest.mark.parametrize("name", ["index.html", "pages/dashboard.html", "pages/analysis-results.html",
                                  "pages/vulnerability-details.html"])
def test_other_pages_load_without_script_errors(server, page, name):
    _analyze_via_api(server)

    page.goto(f"{server}/ui/{name}")
    page.wait_for_load_state("networkidle")

    _no_script_errors(page)
