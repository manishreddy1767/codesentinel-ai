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
