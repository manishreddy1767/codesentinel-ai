"""
Sanitizers: calls that neutralise a value for one kind of sink.

A finding for CWE X is dropped when the flagged line passes the value
through a sanitizer for X - `echo htmlspecialchars($_GET['q'])` is the fixed
form of an XSS, not an XSS. The lists come from what real fixes add: the
functions most often introduced by CVE-fix commits in CrossVul, by language
(see reports/CROSSVUL_EVALUATION.md), plus each platform's standard escaping
APIs.

This is a line-level check, so it cannot see a value sanitized on an earlier
line and stored in a variable; the taint engine handles that case for the
variables it tracks.
"""

from __future__ import annotations

import re

_XSS = [
    # PHP / WordPress / CMSs
    "htmlspecialchars", "htmlentities", "strip_tags", "urlencode", "rawurlencode",
    "esc_html", "esc_attr", "esc_url", "esc_js", "esc_textarea", "wp_kses",
    "html_purifier", "safe_htmlspecialchars", "remove_XSS", "xss_clean", "sanitize_text_field",
    # JavaScript
    "escapeHtml", "escapeHTML", "escape_html", "htmlEncode", "HtmlEncode", "encodeHTML",
    "SanitizeHtml", "sanitizeHtml", "sanitize_html", "DOMPurify.sanitize", "encodeURIComponent",
    "encodeForHTML", "escapeString", "_.escape",
    # Python / Ruby / Java / C#
    "html.escape", "markupsafe.escape", "bleach.clean", "cgi.escape", "escape",
    "ERB::Util.html_escape", "CGI.escapeHTML", "h", "sanitize",
    "StringEscapeUtils.escapeHtml4", "Encode.forHtml", "HttpUtility.HtmlEncode",
    "WebUtility.HtmlEncode", "HtmlEncoder.Default.Encode",
]

_SQL = [
    "intval", "floatval", "is_numeric", "ctype_digit", "settype",
    "escape", "real_escape_string", "mysqli_real_escape_string", "mysql_real_escape_string",
    "pg_escape_string", "pg_escape_literal", "sqlite_escape_string", "esc_sql", "addslashes",
    "quote", "db_param", "raw2sql", "prepare", "bindParam", "bindValue", "bind_param",
    "sanitize_sql", "sanitize_sql_for_conditions", "sanitize_sql_array", "quote_string",
    "validate_token", "connection.quote", "Integer", "int",
]

_CMD = [
    "escapeshellarg", "escapeshellcmd", "shlex.quote", "pipes.quote", "shellescape",
    "Shellwords.escape", "Shellwords.shellescape",
]


def _pattern(names: list[str]) -> re.Pattern[str]:
    alternatives = "|".join(re.escape(name) for name in sorted(set(names), key=len, reverse=True))
    # A call: the name, not preceded by an identifier character or '.' unless
    # the name itself is dotted, then '('.
    return re.compile(rf"(?<![\w$])(?:{alternatives})\s*\(")


SANITIZER_PATTERNS: dict[str, re.Pattern[str]] = {
    "CWE-79": _pattern(_XSS),
    "CWE-89": _pattern(_SQL),
    "CWE-78": _pattern(_CMD),
}

# PHP casts are not calls: `(int)$_GET['id']` is the classic SQL fix.
_SQL_CAST = re.compile(r"\(\s*(int|integer|float|bool)\s*\)\s*\$")


def is_sanitized(cwe: str | None, line: str) -> bool:
    """True if `line` passes a value through a sanitizer for `cwe`."""

    if not cwe or not line:
        return False
    pattern = SANITIZER_PATTERNS.get(cwe)
    if pattern is None:
        return False
    if pattern.search(line):
        return True
    return cwe == "CWE-89" and bool(_SQL_CAST.search(line))


def sanitizer_names() -> set[str]:
    """Every sanitizer name, for the taint engine's sanitizer list."""

    return {name.split(".")[-1] for name in _XSS + _SQL + _CMD}
