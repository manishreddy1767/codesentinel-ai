"""
The static frontend repeats the language list in a few places a browser needs
before the API answers (file picker, history fallback, settings). These
tests fail if any of them drifts from `app/language_registry.py`.
"""

import re
from pathlib import Path

from app.language_registry import LANGUAGES

FRONTEND = Path(__file__).resolve().parents[2] / "frontend"


def test_file_picker_accepts_every_registered_extension():
    html = (FRONTEND / "pages" / "analyze-code.html").read_text(encoding="utf-8")
    accept = re.search(r'id="cs-file-input" type="file" accept="([^"]*)"', html).group(1)

    expected = {e for spec in LANGUAGES.values() for e in spec.extensions}
    assert set(accept.split(",")) == expected


def test_history_fallback_lists_every_language():
    js = (FRONTEND / "assets" / "js" / "history-page.js").read_text(encoding="utf-8")
    fallback = re.search(r"const FALLBACK_LANGUAGES = \[(.*)\];", js).group(1)

    ids = set(re.findall(r'\["([^"]+)", "[^"]+"\]', fallback))
    assert ids == set(LANGUAGES)


def test_settings_page_shows_every_language():
    html = (FRONTEND / "pages" / "settings.html").read_text(encoding="utf-8")
    section = html[html.index(">Supported Languages</label>"):]
    section = section[: section.index("</div>")]

    shown = set(re.findall(r"rounded-md font-code-md text-code-md text-on-surface flex items-center gap-1\">([^<]+)</span>", section))
    assert shown == {spec.label for spec in LANGUAGES.values()}


def test_repository_page_names_every_language():
    js = (FRONTEND / "assets" / "js" / "repository-page.js").read_text(encoding="utf-8")

    for spec in LANGUAGES.values():
        assert spec.label in js, spec.label


def test_settings_page_has_no_inert_controls():
    """Every input, select and button on the settings page is wired to script
    (it has an id the controller uses, or is the connection form's submit).
    The page used to offer toggles for features that do not exist."""

    html = (FRONTEND / "pages" / "settings.html").read_text(encoding="utf-8")
    script = (FRONTEND / "assets" / "js" / "settings-page.js").read_text(encoding="utf-8")
    body = html[html.index("<!-- Right Content Column -->"):]

    controls = re.findall(r"<(input|select|button)\b([^>]*)>", body)
    assert controls, "expected the connection form"
    for tag, attributes in controls:
        if tag == "button" and 'type="submit"' in attributes:
            continue
        control_id = re.search(r'id="([^"]+)"', attributes)
        assert control_id and control_id.group(1) in script, f"inert <{tag}{attributes[:60]}>"
    for removed in ("Save Changes", "AI Explainability", "Session Timeout", "Confidence Threshold"):
        assert removed not in html


def test_pages_load_no_placeholder_avatars_or_inert_header_buttons():
    """Pages used to fetch a stock 'user avatar' from googleusercontent.com on
    every view (there are no user accounts) and show header buttons wired to
    nothing (notifications, theme, help)."""

    for page in [FRONTEND / "index.html", *(FRONTEND / "pages").glob("*.html")]:
        html = page.read_text(encoding="utf-8")
        assert "googleusercontent" not in html, page.name
        for header in re.findall(r"<header\b.*?</header>", html, re.S):
            for button in re.findall(r"<button\b[^>]*>", header):
                assert "id=" in button or 'type="submit"' in button, f"{page.name}: {button[:80]}"
