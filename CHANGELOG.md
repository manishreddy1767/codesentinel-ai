# Changelog

## Unreleased

- CrossVul evaluation scores findings against the lines each fix changed
  (diff computed locally): the detectors locate the vulnerable line in 3.4%
  of 9,923 pairs, with line precision 7.3x chance. Baseline for Phase 2.
- Sanitizer awareness: findings on lines that already escape, cast or quote
  the value for the same weakness are dropped (rules and taint).
- New rules from real fixes: PHP echo of a variable, Ruby ActiveRecord
  interpolated conditions, jQuery .html(value), Django mark_safe(value).
- CrossVul split into dev / held-out test by commit. Held-out: vulnerable
  line located in 114 pairs (was 69), with the right CWE in 75 (was 32).
- Taint: framework sources (Laravel, CodeIgniter, Flask, Django, Tornado,
  Spring, browser location/document) and XSS sinks for PHP, JavaScript,
  Python, Java, Go and Ruby. Held-out: taint locates the vulnerable line in
  20 pairs (was 12).
- Multi-language training data: function-level dataset from CrossVul for PHP,
  JavaScript, Python, Java, Ruby and Go, split by fix commit, leakage-cleaned
  (dataset card in reports/). Model training in progress.

## v1.0.0 — 30 Nov 2026

First release. Details and measurements: `reports/FINAL_EVALUATION.md`,
`reports/CROSSVUL_EVALUATION.md`, `reports/COMPLETION_AUDIT.md`.

### Analysis
- 13 languages: C, C++, Java, JavaScript, TypeScript, Python, Go, Rust, C#,
  PHP, Ruby, Kotlin, Swift — tree-sitter parsing, control-flow and data-flow
  graphs, code property graph.
- Rule and taint detectors for every language: command and SQL injection,
  code eval, unsafe deserialization, XSS, file inclusion, buffer overflow,
  format strings, weak crypto, hardcoded secrets, TLS verification off,
  unsafe Rust.
- CodeBERT model trained on PrimeVul (C/C++): per-function scores, advisory
  only. Test split scored once: F1 0.2332, PR-AUC 0.1632.

### Ways to run it
- Web UI and REST API (analyze snippet / file / ZIP repository, history,
  reports in Markdown or JSON).
- `codesentinel scan` command line: text, JSON, SARIF 2.1.0, Markdown;
  `--fail-on`, `--exclude`, `codesentinel: ignore` suppression.
- GitHub Action with Code Scanning upload; pre-commit hook.
- Docker: one non-root container serving the API and UI.

### Security of the service
- Debug off by default; unexpected errors return a generic message with an
  error id.
- Optional API key, per-client rate limit, CORS without credentials.
- Uploads are parsed, never executed; ZIP handling guards against zip bombs,
  path traversal and symlinks. Source code is never stored.

### Quality
- 847 tests plus 10 browser tests, run in CI on Ubuntu and Windows with a
  Docker smoke test and ruff lint.

### Known limitations
- On real CVE fixes (CrossVul) the rule and taint detectors do not tell a
  vulnerable file from its fixed version (precision at chance). They flag
  risky APIs; they do not yet recognise sanitized or fixed code.
- The model covers C/C++ only and misses most short vulnerable functions.
- Kotlin and Swift have no real-data measurement.
- GATv2 and GraphCodeBERT, part of the original proposal, are not
  implemented.

What comes next: `reports/COMPLETION_GUIDE.md`, phases 2 and 3.
