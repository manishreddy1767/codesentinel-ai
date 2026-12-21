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
import re
from dataclasses import dataclass, field
from functools import cache
from pathlib import PurePath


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
    function_nodes: tuple[str, ...] = ("function_definition",)
    rules: str | None = None
    c_family: bool = False

    @property
    def graph_functions(self):
        if self.id in {"javascript", "typescript"}:
            return self.function_nodes + ("arrow_function", "function_expression")
        return self.function_nodes

    def is_graph_function(self, node):
        return node.type in self.function_nodes or (
            node.type in self.graph_functions and node.parent is not None
            and node.parent.type in {"variable_declarator", "export_statement", "assignment_expression"}
        )

    @property
    def rule_profile(self) -> str:
        return self.rules or self.id

    @property
    def data_flow(self) -> str:
        if self.c_family or self.id in {"python", "java", "javascript", "typescript"}:
            return "reaching_definitions"
        return "source_order"


LANGUAGES: dict[str, LanguageSpec] = {
    spec.id: spec
    for spec in (
        LanguageSpec("c", "C", (".c", ".h"), ("tree_sitter_c", "language"), rules="cpp", c_family=True),
        LanguageSpec(
            "cpp",
            "C++",
            (".cpp", ".cc", ".cxx", ".hpp", ".hh"),
            ("tree_sitter_cpp", "language"),
            aliases=("c++",),
            c_family=True,
        ),
        LanguageSpec("python", "Python", (".py",), ("tree_sitter_python", "language"), aliases=("py",)),
        LanguageSpec(
            "javascript",
            "JavaScript",
            (".js", ".mjs", ".cjs"),
            ("tree_sitter_javascript", "language"),
            aliases=("js",),
            function_nodes=(
                "function_declaration",
                "method_definition",
                "generator_function_declaration",
            ),
        ),
        LanguageSpec(
            "java",
            "Java",
            (".java",),
            ("tree_sitter_java", "language"),
            function_nodes=(
                "method_declaration",
                "constructor_declaration",
            ),
        ),
        LanguageSpec(
            "typescript",
            "TypeScript",
            (".ts", ".tsx", ".mts", ".cts"),
            ("tree_sitter_typescript", "language_typescript"),
            aliases=("ts", "tsx"),
            variants={"tsx": ("tree_sitter_typescript", "language_tsx")},
            function_nodes=("function_declaration", "method_definition", "generator_function_declaration"),
            rules="javascript",
        ),
        LanguageSpec(
            "go",
            "Go",
            (".go",),
            ("tree_sitter_go", "language"),
            aliases=("golang",),
            function_nodes=(
                "function_declaration",
                "method_declaration",
            ),
        ),
        LanguageSpec(
            "rust",
            "Rust",
            (".rs",),
            ("tree_sitter_rust", "language"),
            aliases=("rs",),
            function_nodes=("function_item",),
        ),
        LanguageSpec(
            "csharp",
            "C#",
            (".cs",),
            ("tree_sitter_c_sharp", "language"),
            aliases=("c#", "cs"),
            function_nodes=(
                "method_declaration",
                "constructor_declaration",
                "local_function_statement",
            ),
        ),
        LanguageSpec(
            "php",
            "PHP",
            (".php",),
            ("tree_sitter_php", "language_php"),
            variants={"php_only": ("tree_sitter_php", "language_php_only")},
            function_nodes=(
                "function_definition",
                "method_declaration",
            ),
        ),
        LanguageSpec(
            "ruby",
            "Ruby",
            (".rb",),
            ("tree_sitter_ruby", "language"),
            aliases=("rb",),
            function_nodes=(
                "method",
                "singleton_method",
            ),
        ),
        LanguageSpec(
            "kotlin",
            "Kotlin",
            (".kt", ".kts"),
            ("tree_sitter_kotlin", "language"),
            aliases=("kt",),
            function_nodes=("function_declaration",),
        ),
        LanguageSpec(
            "swift",
            "Swift",
            (".swift",),
            ("tree_sitter_swift", "language"),
            function_nodes=(
                "function_declaration",
                "init_declaration",
            ),
        ),
    )
}

PRIMEVUL_LANGUAGES = ("c", "cpp")
NAMED_FUNCTION_TYPES = frozenset(kind for s in LANGUAGES.values() for kind in s.function_nodes)
# CFG and DFG also traverse closures that are not standalone dataset records.
FUNCTION_SCOPE_TYPES = NAMED_FUNCTION_TYPES | {
    "function_expression",
    "function",
    "arrow_function",
    "lambda_expression",
    "lambda",
    "func_literal",
    "closure_expression",
    "anonymous_function",
    "do_block",
    "lambda_literal",
}
SUPPORTED_LANGUAGES: set[str] = set(LANGUAGES)

ALIASES: dict[str, str] = {alias: spec.id for spec in LANGUAGES.values() for alias in spec.aliases}

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    extension: spec.id for spec in LANGUAGES.values() for extension in spec.extensions
}


def normalize_language(value: str | None) -> str | None:
    """Lower-case, strip and resolve aliases. Unknown names pass through."""

    if value is None:
        return None
    name = value.strip().lower()
    return ALIASES.get(name, name)


def language_for_path(path: str | PurePath) -> str | None:
    name = str(path).lower()
    return EXTENSION_TO_LANGUAGE.get(name) or EXTENSION_TO_LANGUAGE.get(PurePath(name).suffix)


def rule_profile(language: str | None) -> str | None:
    name = normalize_language(language)
    return LANGUAGES[name].rule_profile if name in LANGUAGES else name


def ml_eligible(language: str) -> bool:
    """Deployment allowlist independent of checkpoint self-declarations."""
    return normalize_language(language) in PRIMEVUL_LANGUAGES


def analysis_capabilities(language: str) -> dict:
    spec = LANGUAGES[normalize_language(language)]
    eligible = ml_eligible(spec.id)
    return {
        "graphs": ["AST", "CFG", "DFG", "CPG"],
        "data_flow": spec.data_flow,
        "static_checks": ["rules", "taint"],
        "ml_eligible": eligible,
        "ml_policy": "optional" if eligible else "static_only",
        "limitation": (
            "Optional C/C++ scoring requires verified model assets. "
            "Functions without a usable graph receive no Hybrid score."
            if eligible else
            f"Static analysis only. ML performance for {spec.label} has not been validated for deployment."
        ),
    }


def ml_supported(language: str, declared, *, frozen_graph: bool = False) -> bool:
    """The same language gate applies to text and frozen graph checkpoints."""
    name = normalize_language(language)
    if isinstance(declared, str):
        declared = declared.split(",")
    if not isinstance(declared, (list, tuple, set, frozenset)) or not all(isinstance(x, str) for x in declared):
        return False
    names = {normalize_language(item) for item in declared}
    return ml_eligible(language) and name in names and names.issubset(PRIMEVUL_LANGUAGES)


# Distinctive syntax before ambiguous tokens such as import, let and def.
_SIGNATURES = (
    ("php", r"<\?php|<\?=|\$\w+\s*(?:->|=)|\bfunction\s+\w+\s*\(\s*\$"),
    ("rust", r"\bfn\s+\w+\s*[(<]|\b(?:println|vec)!|^\s*use\s+\w+::"),
    ("go", r"^\s*package\s+\w+\s*$[\s\S]*\bfunc\b|\bfmt\.Print|\bfunc\s+\w+\(.*\)\s*\w+\s*\{"),
    ("swift", r"\bfunc\s+\w+\s*\(|^\s*import\s+(?:Swift|Foundation|UIKit)\b"),
    ("kotlin", r"\bfun\s+\w+\s*\(|\bval\s+\w+\s*[:=]"),
    ("csharp", r"\b(?:using System|Console\.Write|public static void Main\b)"),
    ("cpp", r"\bstd::|\busing namespace\b|#include\s*<iostream>"),
    ("java", r"\b(?:public|private)\s+class\b|\bpublic static void main\b|System\.out\.|import java\."),
    ("c", r"#include\s*<\w+\.h>|\b(?:int|void)\s+main\s*\("),
    ("ruby", r"^\s*(?:puts\b|require\s+['\"]|def\s+[\w.?!]+[^:\n]*$)"),
    ("python", r"^\s*(?:async\s+)?def\s+\w+\s*\(|^\s*(?:from\s+\S+\s+import|elif)\b|\b(?:print|input)\("),
    ("typescript", r"\b(?:interface|type)\s+\w+\s*[={]|\b\w+\s*:\s*(?:string|number|boolean)\b"),
    ("javascript", r"\b(?:console\.log|function\s+|const\s+|let\s+|var\s+)|=>|\bimport\b.*\bfrom\b"),
    ("python", r"^\s*import\s+"),
    ("cpp", r"#include"),
)


def detect_language(code: str, *, filename: str | None = None) -> str:
    if filename and (known := language_for_path(filename)):
        return known
    for name, pattern in _SIGNATURES:
        if re.search(pattern, code, re.MULTILINE):
            return name
    return "unknown"


def grammar_for(language: str, code: str | None = None) -> tuple[str, str]:
    """The (module, function) of the grammar to parse `code` with."""

    language = normalize_language(language)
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
    # A closing tag `</Name>` or a self-closing `<Name ... />`; a cast
    # `<Name>expr` has neither.
    return bool(re.search(r"</[A-Za-z][\w.]*\s*>|<[A-Za-z][\w.]*(\s[^<>]*)?/>", code))


@cache
def load_grammar(module: str, function: str):
    """Import a grammar package and build its tree_sitter.Language (cached)."""

    from tree_sitter import Language

    return Language(getattr(importlib.import_module(module), function)())
