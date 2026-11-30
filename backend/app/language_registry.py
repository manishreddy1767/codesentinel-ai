"""
The single table of languages the analyzer supports.

Everything language-specific that is *not* analysis behaviour lives here: the
id used in requests, its display label, the file extensions that map to it,
the aliases users may type, and how to load its tree-sitter grammar. The
request schema, `/supported-languages`, file and repository uploads and the
parser all read this table, so adding a language is one entry here plus its
analysis rules - the lists can no longer drift apart.

A grammar is imported only when a parser is first requested, so a missing
grammar package makes that one language report `parser_available: false`
instead of breaking the whole service.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from functools import lru_cache


@dataclass(frozen=True)
class LanguageSpec:
    id: str
    label: str
    extensions: tuple[str, ...]
    # (module, function) returning the grammar's language pointer.
    grammar: tuple[str, str]
    aliases: tuple[str, ...] = ()
    # Alternative grammars selected per source text (see `grammar_for`).
    variants: dict[str, tuple[str, str]] = field(default_factory=dict)


LANGUAGES: dict[str, LanguageSpec] = {
    spec.id: spec
    for spec in (
        LanguageSpec("c", "C", (".c", ".h"), ("tree_sitter_c", "language")),
        LanguageSpec(
            "cpp", "C++", (".cpp", ".cc", ".cxx", ".hpp", ".hh"),
            ("tree_sitter_cpp", "language"), aliases=("c++",),
        ),
        LanguageSpec("python", "Python", (".py",), ("tree_sitter_python", "language"), aliases=("py",)),
        LanguageSpec(
            "javascript", "JavaScript", (".js", ".mjs", ".cjs"),
            ("tree_sitter_javascript", "language"), aliases=("js",),
        ),
        LanguageSpec("java", "Java", (".java",), ("tree_sitter_java", "language")),
        LanguageSpec(
            "typescript", "TypeScript", (".ts", ".tsx", ".mts", ".cts"),
            ("tree_sitter_typescript", "language_typescript"), aliases=("ts", "tsx"),
            variants={"tsx": ("tree_sitter_typescript", "language_tsx")},
        ),
        LanguageSpec("go", "Go", (".go",), ("tree_sitter_go", "language"), aliases=("golang",)),
        LanguageSpec("rust", "Rust", (".rs",), ("tree_sitter_rust", "language"), aliases=("rs",)),
        LanguageSpec(
            "csharp", "C#", (".cs",), ("tree_sitter_c_sharp", "language"), aliases=("c#", "cs"),
        ),
        LanguageSpec(
            "php", "PHP", (".php",), ("tree_sitter_php", "language_php"),
            variants={"php_only": ("tree_sitter_php", "language_php_only")},
        ),
        LanguageSpec("ruby", "Ruby", (".rb",), ("tree_sitter_ruby", "language"), aliases=("rb",)),
        LanguageSpec(
            "kotlin", "Kotlin", (".kt", ".kts"), ("tree_sitter_kotlin", "language"), aliases=("kt",),
        ),
        LanguageSpec("swift", "Swift", (".swift",), ("tree_sitter_swift", "language")),
    )
}

SUPPORTED_LANGUAGES: set[str] = set(LANGUAGES)

ALIASES: dict[str, str] = {
    alias: spec.id for spec in LANGUAGES.values() for alias in spec.aliases
}

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    extension: spec.id for spec in LANGUAGES.values() for extension in spec.extensions
}


def normalize_language(value: str | None) -> str | None:
    """Lower-case, strip and resolve aliases. Unknown names pass through."""

    if value is None:
        return None
    name = value.strip().lower()
    return ALIASES.get(name, name)


def grammar_for(language: str, code: str | None = None) -> tuple[str, str]:
    """The (module, function) of the grammar to parse `code` with."""

    spec = LANGUAGES.get(language)
    if spec is None:
        raise ValueError(f"Unsupported parser language: {language}")

    if code is not None:
        # PHP: a file starts with `<?php`, but a pasted snippet usually does
        # not, and the full grammar would read a tag-less snippet as HTML.
        if language == "php" and "<?" not in code:
            return spec.variants["php_only"]
        # TypeScript: JSX only parses with the TSX grammar, and the TSX
        # grammar rejects `<T>expr` casts, so pick by content.
        if language == "typescript" and _looks_like_jsx(code):
            return spec.variants["tsx"]

    return spec.grammar


def _looks_like_jsx(code: str) -> bool:
    import re

    # A closing tag `</Name>` or a self-closing `<Name ... />`; a cast
    # `<Name>expr` has neither.
    return bool(re.search(r"</[A-Za-z][\w.]*\s*>|<[A-Za-z][\w.]*(\s[^<>]*)?/>", code))


@lru_cache(maxsize=None)
def load_grammar(module: str, function: str):
    """Import a grammar package and build its tree_sitter.Language (cached)."""

    from tree_sitter import Language

    return Language(getattr(importlib.import_module(module), function)())
