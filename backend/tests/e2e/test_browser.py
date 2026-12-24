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
    env.pop("ACCOUNT_KEY_HASHES", None)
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
        executable = os.environ.get("CODESENTINEL_CHROMIUM_PATH")
        instance = playwright.chromium.launch(channel=channel, executable_path=executable)
        yield instance
        instance.close()


@pytest.fixture
def page(browser):
    context = browser.new_context(accept_downloads=True)
    # The dashboard and all of its assets must work with no external requests.
    errors: list[str] = []
    def route(route):
        url = route.request.url
        if url.startswith("http://127.0.0.1:"):
            route.continue_()
        else:
            errors.append(f"External resource requested: {url}")
            route.abort()

    context.route("**/*", route)
    page = context.new_page()
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.errors = errors
    yield page
    context.close()


def _no_script_errors(page):
    assert not page.errors, page.errors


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
    sync_api.expect(language.locator("option")).to_have_count(14)  # Auto and all 13 languages
    sync_api.expect(language).to_have_value("auto")
    page.click("#cs-example")
    sync_api.expect(page.locator("#cs-code-editor")).to_have_value("".join([
        "#include <cstring>\nvoid process(char* input) {\n",
        "    char buffer[64];\n    strcpy(buffer, input);\n}",
    ]))
    page.click("#cs-clear")
    sync_api.expect(page.locator("#cs-code-editor")).to_have_value("")
    page.fill("#cs-filename", "example.c")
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
    assert page.evaluate("JSON.parse(sessionStorage.getItem('codesentinel.lastResult')).filename") == "example.c"
    _no_script_errors(page)


def test_file_upload_is_analyzed(server, page, tmp_path):
    source = tmp_path / "upload.php"
    source.write_text("<?php\nsystem($_GET['c']);\n")
    page.goto(f"{server}/ui/pages/analyze-code.html")
    sync_api.expect(page.locator("#cs-language option")).to_have_count(14)

    page.click("#cs-tab-upload")
    sync_api.expect(page.locator("#cs-language")).to_have_value("")
    page.set_input_files("#cs-file-input", str(source))
    page.click("#cs-analyze-button")

    sync_api.expect(page.locator("#cs-results")).to_contain_text("CWE-78", timeout=20000)
    sync_api.expect(page.locator("#cs-results")).to_contain_text("Static analysis only")
    assert page.evaluate("JSON.parse(sessionStorage.getItem('codesentinel.lastResult')).language") == "php"
    _no_script_errors(page)


def test_drop_with_override_preserves_pasted_source(server, page):
    page.goto(f"{server}/ui/pages/analyze-code.html")
    language = page.locator("#cs-language")
    sync_api.expect(language).to_have_value("auto")
    page.fill("#cs-code-editor", "int main(void) { return 0; }")
    language.select_option("c")
    page.click("#cs-tab-upload")
    page.locator("#cs-file-row").evaluate("""zone => {
        const data = new DataTransfer();
        data.items.add(new File(["eval(input())"], "script.txt", { type: "text/plain" }));
        zone.dispatchEvent(new DragEvent("drop", { dataTransfer: data, bubbles: true }));
    }""")
    sync_api.expect(page.locator("#cs-status-line")).to_contain_text("script.txt")
    language.select_option("python")
    page.click("#cs-analyze-button")
    sync_api.expect(page.locator("#cs-results")).to_contain_text("CWE-95")
    page.click("#cs-tab-paste")
    sync_api.expect(language).to_have_value("c")
    sync_api.expect(page.locator("#cs-code-editor")).to_have_value("int main(void) { return 0; }")
    _no_script_errors(page)


def test_mobile_auto_detection_severity_filter_and_stale_results(server, page):
    page.set_viewport_size({"width": 375, "height": 812})
    page.goto(f"{server}/ui/pages/analyze-code.html")
    page.click("#menu")
    sync_api.expect(page.locator("#navigation")).to_be_visible()
    page.keyboard.press("Escape")
    sync_api.expect(page.locator("#navigation")).to_be_hidden()
    sync_api.expect(page.locator("#cs-language")).to_have_value("auto")
    page.fill("#cs-filename", "input.c")
    page.fill("#cs-code-editor", "void f(char *s){\n char b[8];\n gets(b);\n strcpy(b, s);\n}")
    page.press("#cs-code-editor", "Control+Enter")
    results = page.locator("#cs-results")
    sync_api.expect(results).to_contain_text("CWE-120")
    sync_api.expect(results).to_contain_text("ML scoring is disabled")
    assert page.evaluate("JSON.parse(sessionStorage.getItem('codesentinel.lastResult')).language") == "c"
    page.get_by_label("Filter findings by severity").select_option("CRITICAL")
    sync_api.expect(results.locator("article:visible")).to_have_count(1)
    sync_api.expect(results.locator("article:visible")).to_contain_text("CWE-242")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.fill("#cs-code-editor", "int main(void) { return 0; }")
    sync_api.expect(results).to_contain_text("Source changed")
    sync_api.expect(results.locator("article")).to_have_count(0)
    _no_script_errors(page)


def test_repository_upload_shows_files(server, page, tmp_path):
    archive = tmp_path / "repo.zip"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("src/a.c", VULN_C)
        z.writestr("web/b.js", "document.write(location.hash);\n")
        z.writestr("src/incomplete.py", "def broken(:\n    return (")
        z.writestr("node_modules/x.js", "eval(x)\n")
    archive.write_bytes(buffer.getvalue())

    page.goto(f"{server}/ui/pages/repository-analysis.html")
    page.set_input_files("#cs-repo-file", str(archive))
    page.click("#cs-repo-submit")

    results = page.locator("#cs-results")
    sync_api.expect(results).to_contain_text("src/a.c", timeout=30000)
    sync_api.expect(results).to_contain_text("web/b.js")
    sync_api.expect(results).to_contain_text("Syntax errors in 1 file")
    sync_api.expect(results.locator("tr").filter(has_text="src/incomplete.py")).to_contain_text("Partial parse")
    sync_api.expect(results).not_to_contain_text("node_modules")
    sync_api.expect(results).to_contain_text("Model scores: not available")
    _no_script_errors(page)


def test_history_lists_filters_and_deletes(server, page):
    stored = _analyze_via_api(server)

    row_selector = f'#cs-results tr[data-analysis-id="{stored["analysis_id"]}"]'

    page.goto(f"{server}/ui/pages/history.html")
    sync_api.expect(page.locator(row_selector)).to_be_visible(timeout=15000)

    language_filter = page.locator("#cs-filters select").first
    sync_api.expect(language_filter.locator("option")).to_have_count(15)  # All + multi + 13
    language_filter.select_option("python")
    sync_api.expect(page.locator(row_selector)).to_have_count(0)
    language_filter.select_option("")
    sync_api.expect(page.locator(row_selector)).to_be_visible()

    page.evaluate("async () => (await import('/ui/assets/js/api.js')).setApiKey('browser-test')")
    page.evaluate("item => sessionStorage.setItem('codesentinel.lastResult', JSON.stringify(item))", stored)
    trigger = page.locator(row_selector).get_by_role("button", name="Delete")
    trigger.click()
    dialog = page.get_by_role("dialog")
    sync_api.expect(dialog.get_by_role("button", name="Cancel")).to_be_focused()
    page.keyboard.press("Escape")
    sync_api.expect(trigger).to_be_focused()
    trigger.click()
    with page.expect_request(lambda request: request.method == "DELETE") as deletion:
        dialog.get_by_role("button", name="Delete").click()
    assert deletion.value.headers["x-api-key"] == "browser-test"
    sync_api.expect(page.locator(row_selector)).to_have_count(0, timeout=15000)
    assert page.evaluate("sessionStorage.getItem('codesentinel.lastResult')") is None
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


def test_reports_paging_and_failed_archive_display(server, page):
    def history(route):
        offset = 50 if "offset=50" in route.request.url else 0
        items = [
            {"analysis_id": str(i), "filename": f"source-{i}.c", "language": "c", "kind": "file",
             "security_score": 100, "risk_level": "LOW", "total_findings": 0}
            for i in range(offset, min(offset + 50, 51))
        ]
        route.fulfill(json={"items": items, "total": 51, "limit": 50, "offset": offset})

    page.route("**/analyses?*", history)
    page.goto(f"{server}/ui/pages/reports.html")
    page.get_by_role("button", name="Older").click()
    sync_api.expect(page.locator("#cs-results")).to_contain_text("source-50.c")
    page.get_by_role("button", name="Newer").click()
    sync_api.expect(page.locator("#cs-results")).to_contain_text("source-0.c")

    # Historical failures can carry an invalid perfect score.
    page.evaluate("item => sessionStorage.setItem('codesentinel.lastResult', JSON.stringify(item))", {
        "kind": "repository", "files": [{"path": "broken.c", "language": "c", "error": "failed"}],
        "security_risk": {"security_score": 100, "risk_level": "LOW"}, "vulnerabilities": [],
    })
    page.goto(f"{server}/ui/pages/analysis-results.html")
    results = page.locator("#cs-results")
    sync_api.expect(results).to_contain_text("No security score is available")
    sync_api.expect(results).not_to_contain_text("No static findings")
    sync_api.expect(results).not_to_contain_text("100")
    _no_script_errors(page)


def test_workspace_navigation_and_brand(server, page):
    page.emulate_media(reduced_motion="reduce")
    for route in sorted((ROOT / "frontend/pages").glob("*.html")):
        page.goto(f"{server}/ui/pages/{route.name}")
        logo = page.locator(".brand img")
        assert logo.get_attribute("src").endswith("2eda700e-fe8b-47e8-b565-3489647a6bcb.png")
        page.wait_for_function("document.querySelector('.brand img').naturalWidth > 0")
        for width in (1440, 820, 390):
            page.set_viewport_size({"width": width, "height": 850})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), route.name
        menu = page.locator("#menu")
        sync_api.expect(menu).to_have_css("transition-duration", "0s")
        menu.press("Enter")
        page.keyboard.press("Tab")
        sync_api.expect(page.locator("#navigation a").first).to_be_focused()
        page.keyboard.press("Escape")
        sync_api.expect(menu).to_be_focused()
        sync_api.expect(page.locator("#navigation")).to_be_hidden()
    _no_script_errors(page)


def test_tab_key_and_text_rendering(server, page):
    page.goto(f"{server}/ui/pages/settings.html")
    page.fill("#cs-api-key", "test-tab-only")
    page.click("#cs-connection-form button[type=submit]")
    sync_api.expect(page.locator("#cs-connection-status")).to_contain_text("Connected")
    assert page.evaluate("localStorage.getItem('codesentinel.apiKey')") is None
    page.reload()
    sync_api.expect(page.locator("#cs-api-key")).to_have_value("test-tab-only")
    page.evaluate("sessionStorage.setItem('codesentinel.lastResult', 'previous account')")
    page.fill("#cs-api-key", "second-tab-key")
    page.click("#cs-connection-form button[type=submit]")
    assert page.evaluate("sessionStorage.getItem('codesentinel.lastResult')") is None
    page.fill("#cs-base-url", "https://example.invalid")
    sync_api.expect(page.locator("#cs-api-key")).to_have_value("")
    assert page.evaluate("""async () => {
        const {el} = await import('/ui/assets/js/render.js');
        const text = '<em>source & finding</em>';
        const node = el('p', '', text);
        return node.textContent === text && node.childElementCount === 0;
    }""")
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
