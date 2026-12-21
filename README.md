# CodeSentinel AI

[Frozen v1.0 models](releases/v1.0/README.md) · [Research and repository audit](research/README.md)

[![tests](https://github.com/manishreddy1767/codesentinel-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/manishreddy1767/codesentinel-ai/actions/workflows/tests.yml)

Source-code vulnerability detection: a FastAPI service that parses 13
languages with tree-sitter (C, C++, Java, JavaScript, TypeScript, Python, Go,
Rust, C#, PHP, Ruby, Kotlin, Swift), builds a code property graph
(AST + CFG + DFG), runs rule-based and taint analysis, scores C/C++ functions
with a CodeBERT classifier trained on PrimeVul, stores results, and serves a
static web frontend.

## Status (30 Nov 2026)

| Area | State |
|---|---|
| Backend API — analyze snippet / file / ZIP repository, history, stats, reports, delete, health | complete, tested |
| AST, CFG, DFG, code property graph — 13 languages | complete, tested per construct per language |
| Rule and taint detectors — 13 languages | complete; corpus-tested; on real CVE-fix pairs (CrossVul, 11 languages) they do **not** separate vulnerable from fixed files — see below |
| Frontend — dashboard, analyze, results, details, history, reports, repository | complete, every page on the live API |
| CodeBERT model — trained 6 epochs, test split evaluated once | complete (results below) |
| Model scores in the API, results page and reports | complete (C/C++, advisory) |
| Multi-language model (PHP, JS, Python, Java, Ruby, Go) | **complete, tested once** — F1 0.2335, PR-AUC 0.1643; see `reports/MULTILANG_DATASET_CARD.md` |
| Command line (`codesentinel scan`, SARIF), GitHub Action, pre-commit hook | complete, checked in CI |
| CI (Ubuntu + Windows, Docker, CLI, browser tests, lint) · Docker image | complete, green |
| Security: debug off, optional API key, rate limit, CORS without credentials | complete, tested |
| Tests | **899 passing**, plus 11 opt-in (1 real-checkpoint, 10 browser) |

## Results

PrimeVul **test** split (25,911 functions, 695 vulnerable), scored once, at the
threshold frozen on validation:

| Detector | Precision | Recall | **F1** | **PR-AUC** |
|---|---|---|---|---|
| **CodeBERT (this project)** | 0.1739 | 0.3540 | **0.2332** | **0.1632** |
| Rules engine | 0.1132 | 0.0432 | 0.0625 | 0.0305 |
| Taint engine | 0.0000 | 0.0000 | 0.0000 | 0.0268 |
| CodeBERT, PrimeVul paper (Ding et al.) | — | — | 0.2086 | — |
| Chance (always positive) | 0.0268 | 1.0000 | 0.0522 | 0.0268 |

- The model's F1 is more than 3× the rules engine's (rules re-measured
  after two false-positive fixes on 30 Nov) and reaches 6.1× chance
  PR-AUC; it is at or slightly above the published CodeBERT result.
- About **one alert in six is a real vulnerability** (246 found, 1,169 false
  alarms, 449 missed).
- **Main limitation: length bias.** Recall is 0 for functions under 360
  characters and 0.57 for the longest tenth, so short vulnerable functions are
  rarely flagged. This is why the model's score is shown beside the rule
  findings and never changes the security score.

Full results, protocol and error analysis: [reports/FINAL_EVALUATION.md](reports/FINAL_EVALUATION.md).

**Rule and taint detectors on real CVE fixes (CrossVul).** On 9,923
before/after pairs in 11 languages, precision is 0.499 and PR-AUC 0.500
against a 0.50 chance rate: the detectors fire on risky APIs, but those APIs
are still present after the typical one-line fix. Details and next steps:
[reports/CROSSVUL_EVALUATION.md](reports/CROSSVUL_EVALUATION.md); the plan to
finish the project: [reports/COMPLETION_GUIDE.md](reports/COMPLETION_GUIDE.md).

## Layout

```
backend/
├── app/        FastAPI service: AST / CFG / DFG / CPG, rule + taint
│               detection, risk scoring, SQLite result store, reports
├── ml/         CodeBERT vulnerability classifier  -> backend/ml/README.md
└── tests/      pytest suite (API, graphs, detectors, ML pipeline)
frontend/       static pages + ES modules talking to the API
data/           datasets, checkpoints, the analysis DB (gitignored) -> data/README.md
reports/        final evaluation, dataset card, protocol, reproducibility, audit
scripts/        data rebuild, training supervisor, checkpoint verification, analysis tools
```

## Setup

```bash
python -m venv .venv
# PyTorch first: CUDA wheels are only on the PyTorch index (see requirements-ml.txt)
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r backend/requirements.txt
```

| File | Installs |
|---|---|
| `backend/requirements-app.txt` | API only — enough to run the analyzer and frontend (no torch) |
| `backend/requirements-ml.txt` | + ML pipeline |
| `backend/requirements-dev.txt` / `requirements.txt` | + test suite |

## Run

```bash
# API on :8000 (from backend/)
cd backend && ../.venv/Scripts/python -m uvicorn app.main:app --reload --port 8000

# Frontend on :5500 (from frontend/), then open http://localhost:5500
cd frontend && ../.venv/Scripts/python -m http.server 5500
```

### Command line

```bash
pip install .                                    # provides the `codesentinel` command
codesentinel scan src/                           # file, directory or .zip
codesentinel scan . --format sarif -o results.sarif
codesentinel scan . --fail-on high               # exit 1 if any HIGH or CRITICAL finding
codesentinel scan app.zip --format markdown -o report.md
codesentinel languages
```

Formats: `text` (default), `json`, `sarif` (2.1.0, for GitHub code scanning
and other CI tools) and `markdown`. `--min-severity` hides lower findings from
the report without changing the `--fail-on` gate. Vendored directories
(`node_modules`, `vendor`, …), files over 1 MB and non-UTF-8 files are skipped
and counted. Nothing is stored or executed. `--ml` adds CodeBERT scores for
C/C++ when run from a source checkout with torch and a trained checkpoint.

### In CI and before each commit

GitHub Action — scans and uploads SARIF to the repository's
Security → Code scanning tab, with alerts on pull-request diffs:

```yaml
permissions: { contents: read, security-events: write }
steps:
  - uses: actions/checkout@v4
  - id: scan
    uses: manishreddy1767/codesentinel-ai@main
    with:
      paths: src
      exclude: "tests/* vendor/*"
      fail-on: HIGH          # optional: fail the job
  - uses: github/codeql-action/upload-sarif@v3
    if: always()
    with: { sarif_file: "${{ steps.scan.outputs.sarif-file }}" }
```

This repository scans itself the same way
(`.github/workflows/codesentinel-scan.yml`).

pre-commit hook — blocks commits that add HIGH or CRITICAL findings:

```yaml
repos:
  - repo: https://github.com/manishreddy1767/codesentinel-ai
    rev: main
    hooks:
      - id: codesentinel
```

A reviewed line can be silenced with a `codesentinel: ignore` comment; such
lines are counted in every report.

### With Docker

```bash
docker compose up --build
# web UI:   http://localhost:8000/ui/
# API docs: http://localhost:8000/docs
```

One container serves the API and the web UI, runs as a non-root user, and
keeps analyses in the `codesentinel-data` volume. Model scores are off in the
default image; build with `WITH_ML=1` (in `docker-compose.yml`) and put
`checkpoints/best_codebert.pt` and `checkpoints/decision_policy.json` in the
volume to enable them. `DEBUG` is off by default: unexpected errors return a
generic message with an error id that matches the server log.

### Deploying

Every setting is an environment variable (or a line in `backend/.env`):

| Variable | Default | Purpose |
|---|---|---|
| `API_KEY` | unset | when set, every route except `/health` needs `X-API-Key: <key>`; enter it in the UI under Settings → API connection |
| `RATE_LIMIT_PER_MINUTE` | `0` (off; `30` in Docker) | analyses per client IP per minute; excess requests get 429 with `Retry-After` |
| `CORS_ALLOW_ORIGINS` | local dev origins | comma-separated origins allowed to call the API from a browser; credentials are never allowed |
| `DEBUG` | `false` | when true, error responses include exception text |
| `DATABASE_PATH` | `data/codesentinel.db` | SQLite file for stored analyses |
| `SERVE_FRONTEND` | unset (set in Docker) | directory of the web UI to serve at `/ui/` |
| `MAX_UPLOAD_BYTES`, `MAX_ARCHIVE_BYTES`, `MAX_REPOSITORY_FILES` | 1 MB, 20 MB, 500 | upload limits |
| `ML_ENABLED`, `ML_CHECKPOINT_PATH`, `ML_POLICY_PATH`, `ML_DEVICE` | on, `data/checkpoints/…`, cpu | model scores |

The rate limit keys on the client's socket address. Behind a reverse proxy
every user shares the proxy's address, so rate-limit in the proxy instead
and leave `RATE_LIMIT_PER_MINUTE=0`.

Interactive API docs: <http://127.0.0.1:8000/docs>. Analyses are stored in
`data/codesentinel.db`; set `DATABASE_PATH` to move it. Source code is never
stored — only findings and a SHA-256 of the input.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status, version, storage, per-language parser and ML-model checks |
| GET | `/supported-languages` | languages, extensions, parser availability |
| POST | `/analyze` | analyze a code snippet (JSON); C/C++ also get per-function model scores |
| POST | `/analyze/file` | analyze one uploaded source file (≤ 1 MB) |
| POST | `/analyze/repository` | analyze every source file in a ZIP (≤ 20 MB, 500 files); never extracted or executed |
| GET | `/analyses` | stored analyses, newest first; `limit`, `offset`, `language`, `risk_level` |
| GET | `/analyses/stats` | totals across stored analyses |
| GET | `/analysis/{id}` | one stored analysis, exactly as first returned |
| GET | `/analysis/{id}/report` | download as Markdown (`format=markdown`) or JSON |
| DELETE | `/analysis/{id}` | delete a stored analysis |

## Supported languages

| Language | Extensions | Typical findings |
|---|---|---|
| C, C++ | `.c .h .cpp .cc .cxx .hpp .hh` | unsafe copies, format strings, command injection, weak crypto |
| Java | `.java` | `Runtime.exec`, SQL concatenation, `ObjectInputStream`, weak crypto |
| JavaScript, TypeScript | `.js .mjs .cjs .ts .tsx .mts .cts` | `eval`, `innerHTML`, `child_process`, SQL templates |
| Python | `.py` | `eval`, `os.system`, `shell=True`, SQL formatting, pickle/yaml |
| Go | `.go` | `exec.Command`, SQL via `Sprintf`, `template.HTML`, `fmt.Printf(var)`, TLS verify off |
| Rust | `.rs` | shell `Command`, SQL via `format!`, `unsafe`, `transmute` |
| C# | `.cs` | `Process.Start`, `SqlCommand` concatenation/interpolation, `BinaryFormatter`, `Html.Raw`, XXE |
| PHP | `.php` | `system`/`shell_exec`, `mysqli_query` with `$_GET`, `eval`, `unserialize`, dynamic `include`, echoed superglobals |
| Ruby | `.rb` | `system`/backticks with `#{}`, `find_by_sql`, `eval`, `Marshal.load`, `html_safe` |
| Kotlin | `.kt .kts` | `Runtime.exec`, `rawQuery` templates, `ObjectInputStream`, `addJavascriptInterface` |
| Swift | `.swift` | `Process`, `sqlite3_exec` interpolation, `NSKeyedUnarchiver`, `Insecure.MD5` |

Every language also gets hardcoded-secret and weak-crypto checks. The
language list lives in one place, `backend/app/language_registry.py`; rules
for the eight languages added on 30 Nov are in
`backend/app/services/language_rules.py`.

## Static analysis coverage

CFG and DFG construction covers all thirteen languages: if/else/elif/elsif,
while/until, do-while/repeat-while, C-style and range for loops (including
Go's three `for` forms and Rust `loop`), break/continue/next, return,
throw/raise/panic, try/catch/rescue/finally/ensure (and Swift `do`/`catch`,
`guard`), parameters, declarations, plain/compound/destructuring assignment,
and module-level script code. Known limits — `switch`/`match`/`when` as one
node, flow-insensitive DFG across branches — are documented at the top of
`backend/app/services/cfg_service.py` and `dfg_service.py`.

Detectors cover, per language, the classes listed in
`backend/tests/test_language_corpus.py`. That file is a regression corpus,
not a benchmark; measured real-data results (C/C++ only — PrimeVul has no
other languages) are in `reports/FINAL_EVALUATION.md`.

## Model scores in the API

For C and C++ input, `/analyze` and `/analyze/file` also return an
`ml_prediction` section: every function is scored by the trained CodeBERT
classifier and compared with the threshold frozen on the validation split
(`data/checkpoints/decision_policy.json`). The results page shows it as a
separate panel and the Markdown report includes it.

It is deliberately additive: it never creates findings and never changes the
security score, because at its operating point the model is a ranking signal
for review, not a verdict (see `reports/FINAL_EVALUATION.md`). Other languages
are reported as not applicable — the model was trained on C/C++ only.

The model loads lazily on CPU on the first C/C++ request (~0.5 GB RAM). If the
checkpoint or policy is missing, the policy is older than the checkpoint, or
torch is not installed, the section reports `available: false` with the
reason and the rest of the analysis is unaffected. `GET /health` reports
`checks.ml_model` without loading it. Settings (env vars): `ML_ENABLED`,
`ML_CHECKPOINT_PATH`, `ML_POLICY_PATH`, `ML_DEVICE` (`cpu`/`cuda`),
`ML_MAX_FUNCTIONS` (50).

## ML module

A hierarchical [`microsoft/codebert-base`](https://huggingface.co/microsoft/codebert-base)
classifier that predicts whether a function is vulnerable (`1`) or benign (`0`),
trained on PrimeVul. Full documentation — data pipeline, class imbalance,
chunking, architecture, training, checkpoint/resume, threshold selection and
evaluation — is in **[backend/ml/README.md](backend/ml/README.md)**; the exact
command sequence is in [reports/REPRODUCIBILITY.md](reports/REPRODUCIBILITY.md).

## Tests

From the repository root (the root `conftest.py` sets up both import roots
and gives every test its own throwaway analysis database):

```bash
.venv/Scripts/python -m pytest backend/tests -q
```

No dataset, checkpoint or GPU is required; ML tests use a fake model, and the
one test that scores with the real checkpoint runs only with
`CODESENTINEL_ML_E2E=1`. 899 tests pass on a CPU-only install. Browser tests
(Playwright) run with `CODESENTINEL_E2E=1`; see `backend/tests/e2e/`.

## Documentation

| Document | Contents |
|---|---|
| [reports/COMPLETION_GUIDE.md](reports/COMPLETION_GUIDE.md) | step-by-step guide to completing the project, with a definition of done |
| [reports/PROGRESS_REPORT.md](reports/PROGRESS_REPORT.md) | what is done, what is left, estimates and recommended order |
| [reports/CROSSVUL_EVALUATION.md](reports/CROSSVUL_EVALUATION.md) | rule and taint detectors on 9,923 real CVE-fix pairs in 11 languages |
| [reports/FINAL_EVALUATION.md](reports/FINAL_EVALUATION.md) | test results, epoch trend, threshold and calibration, hybrids, error analysis |
| [reports/COMPLETION_AUDIT.md](reports/COMPLETION_AUDIT.md) | every requirement with status and evidence |
| [reports/REPRODUCIBILITY.md](reports/REPRODUCIBILITY.md) | environment and the exact commands, data to test evaluation |
| [reports/EXPERIMENT_PROTOCOL.md](reports/EXPERIMENT_PROTOCOL.md) | the evaluation protocol, fixed in advance, and its recorded deviations |
| [reports/DATASET_CARD.md](reports/DATASET_CARD.md) | PrimeVul as used here: leakage audit, splits, imbalance |
| [reports/RESEARCH_CONTRIBUTION.md](reports/RESEARCH_CONTRIBUTION.md) | what was proposed vs built, and which claims are measured |
| [PROJECT_STATUS.md](PROJECT_STATUS.md) | phase-by-phase status |
| [backend/ml/README.md](backend/ml/README.md) | the ML pipeline in detail |

## Roadmap

Done on 30 Nov: CLI, CI, pull-request scanning, Docker, hardening, browser
tests (Phase 1 of [the completion guide](reports/COMPLETION_GUIDE.md)).
Not implemented yet — estimates are rough:

| Item | What it involves | Estimate |
|---|---|---|
| **Detector trust** | line-level CrossVul scoring against the fix diffs, sanitizer-aware rules, more taint sources and sinks | ~4–6 days |
| **More languages — model** | dataset built and audited (6 languages, 1,741 vulnerable training functions); six-epoch Run 2 completed; epoch 3 selected; test PR-AUC 0.1643, F1 0.2335 | per-language API integration and confidence work remain |

Also not implemented: GraphCodeBERT and GATv2 graph models, multi-seed training
runs, and a fix for the model's length bias.
