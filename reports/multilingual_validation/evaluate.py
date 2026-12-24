"""Offline fixture evaluation. Run from the repository root with PYTHONPATH=backend."""

import json
from pathlib import Path

from app.language_registry import SUPPORTED_LANGUAGES
from app.services.analyzer import analyze_code
from app.services.ml_service import score_code
from backend.tests.test_language_corpus import SAFE, VULNERABLE

# Each synthetic login function passes either a fixed credential or a credential
# supplied by the caller. The dummy string has no connection to any live service.
LOGIN = {
    "c": "void login(const char *secret) {\n  authenticate(VALUE);\n}",
    "cpp": "void login(const char *secret) {\n  authenticate(VALUE);\n}",
    "python": "def login(secret):\n    authenticate(VALUE)\n",
    "javascript": "function login(secret) {\n  authenticate(VALUE);\n}",
    "typescript": "function login(secret: string) {\n  authenticate(VALUE);\n}",
    "java": "class Client { void login(String secret) {\n  authenticate(VALUE);\n} }",
    "go": "package client\nfunc login(secret string) {\n  authenticate(VALUE)\n}",
    "rust": "fn login(secret: &str) {\n  authenticate(VALUE);\n}",
    "csharp": "class Client { void Login(string secret) {\n  Authenticate(VALUE);\n} }",
    "ruby": "def login(secret)\n  authenticate(VALUE)\nend",
    "php": "<?php function login($secret) {\n  authenticate(VALUE);\n}",
    "swift": "func login(_ secret: String) {\n  authenticate(VALUE)\n}",
    "kotlin": "fun login(secret: String) {\n  authenticate(VALUE)\n}",
}

# Independent pairs exercise bounds, lifetime and format handling.
PAIRS = [
    ("array read", "CWE-125", "int get(unsigned i) {\n  int a[4] = {0};\n  return EXPR;\n}",
     "a[i]", "i < 4 ? a[i] : -1"),
    ("array write", "CWE-787", "void put(unsigned i) {\n  int a[4] = {0};\n  EXPR;\n}",
     "a[i] = 1", "if (i < 4) a[i] = 1"),
    ("pointer lifetime", "CWE-416",
     "int read_value(int *p) {\n  if (!p) return 0;\n  EXPR;\n  return value;\n}",
     "free(p); int value = *p", "int value = *p; free(p)"),
    ("message format", "CWE-134", "void log_message(const char *text) {\n  (void)text;\n  EXPR;\n}",
     "fprintf(stderr, text)", 'fprintf(stderr, "%s", text)'),
]


def cases():
    assert set(LOGIN) == SUPPORTED_LANGUAGES
    for language, name, code, cwe, line in VULNERABLE:
        yield "regression", language, name, code, cwe, line
    for language, name, code in SAFE:
        yield "regression", language, name, code, None, None
    for language, template in LOGIN.items():
        line = template.split("VALUE")[0].count("\n") + 1
        yield "paired", language, "fixed credential", template.replace("VALUE", '"demo-only-8492"'), "CWE-798", line
        arg = "$secret" if language == "php" else "secret"
        yield "paired", language, "caller credential", template.replace("VALUE", arg), None, None
    for language in ("c", "cpp"):
        for name, cwe, template, bad, good in PAIRS:
            yield "paired", language, name, template.replace("EXPR", bad), cwe, 3
            yield "paired", language, name, template.replace("EXPR", good), None, None


def outcome(expected, actual):
    return ("T" if expected == actual else "F") + ("P" if actual else "N")


def evaluate():
    rows = []
    for num, (group, lang, name, code, cwe, line) in enumerate(cases(), start=1):
        findings = analyze_code(code, lang)["vulnerabilities"]
        prediction = score_code(code, lang)
        if lang not in ("c", "cpp"):
            assert prediction.get("unsupported_language") and not prediction["available"]
        row = dict(id=num, group=group, language=lang, name=name, code=code,
                   expected_cwe=cwe, expected_line=line, static=outcome(bool(cwe), bool(findings)),
                   findings=[{k: f.get(k) for k in ("type", "severity", "cwe", "line")} for f in findings],
                   ml="unsupported" if prediction.get("unsupported_language") else "unscored")
        if prediction["available"]:
            assert prediction["model"]["name"] == "Hybrid R-GCN V2" and prediction["model"]["epoch"] == 2
            row["ml"] = outcome(bool(cwe), prediction["flagged"])
        if lang in ("c", "cpp"):
            row["prediction"] = prediction
        rows.append(row)
    Path(__file__).with_name("results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n",
                                                     encoding="utf-8")
    print(len(rows), "cases complete")


if __name__ == "__main__":
    evaluate()
