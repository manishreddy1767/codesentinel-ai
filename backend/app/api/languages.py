"""
GET /supported-languages

Reports the languages the analyzer can actually parse, so the frontend
populates its language selector from the backend rather than from a hardcoded
list that can drift out of sync with `SUPPORTED_LANGUAGES`.

Each entry reports whether a tree-sitter grammar is importable *right now*.
A language whose grammar package is missing is returned with
`parser_available: false` rather than being hidden, because silently omitting
it would make a real installation problem look like an intentional limitation.
"""

from fastapi import APIRouter

from app.language_registry import ALIASES, LANGUAGES, SUPPORTED_LANGUAGES, analysis_capabilities

router = APIRouter(tags=["Metadata"])

# Kept for importers: label and extensions per language, from the registry.
LANGUAGE_INFO = {
    spec.id: {"label": spec.label, "extensions": list(spec.extensions)}
    for spec in LANGUAGES.values()
}


def _parser_available(language: str) -> bool:
    """True if a parser can actually be built for this language."""

    try:
        from app.services.parser_service import get_parser

        return get_parser(language) is not None
    except Exception:  # noqa: BLE001
        # A missing grammar package raises ImportError; a bad language name
        # raises ValueError. Either way the honest answer is "not available".
        return False


@router.get("/supported-languages")
async def supported_languages():
    languages = []

    for name in sorted(SUPPORTED_LANGUAGES):
        info = LANGUAGE_INFO.get(name, {})
        languages.append(
            {
                "id": name,
                "label": info.get("label", name),
                "extensions": info.get("extensions", []),
                "parser_available": _parser_available(name),
                "capabilities": analysis_capabilities(name),
            }
        )

    return {
        "languages": languages,
        "aliases": ALIASES,
        "count": len(languages),
    }
