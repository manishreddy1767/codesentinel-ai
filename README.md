# codesentinel-ai

Source-code vulnerability detection: a FastAPI service that parses C, C++,
Java, JavaScript and Python with tree-sitter, builds a code property graph
(AST + CFG + DFG), runs rule-based and taint analysis, stores results, and
serves a static web frontend. A separate CodeBERT classifier pipeline is
trained and evaluated on PrimeVul.

## Layout

```
backend/
├── app/        FastAPI service: AST / CFG / DFG / CPG, rule + taint
│               detection, risk scoring, SQLite result store, reports
├── ml/         CodeBERT vulnerability classifier  -> backend/ml/README.md
└── tests/      pytest suite (API, graphs, detectors, ML pipeline)
frontend/       static pages + ES modules talking to the API
data/           datasets, checkpoints, the analysis DB (gitignored) -> data/README.md
reports/        dataset card, protocol, reproducibility, completion audit
scripts/        training supervisor, checkpoint verification, analysis tools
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

Interactive API docs: <http://127.0.0.1:8000/docs>. Analyses are stored in
`data/codesentinel.db`; set `DATABASE_PATH` to move it. Source code is never
stored — only findings and a SHA-256 of the input.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status, version, storage and per-language parser checks |
| GET | `/supported-languages` | languages, extensions, parser availability |
| POST | `/analyze` | analyze a code snippet (JSON) |
| POST | `/analyze/file` | analyze one uploaded source file (≤ 1 MB) |
| POST | `/analyze/repository` | analyze every source file in a ZIP (≤ 20 MB, 500 files); never extracted or executed |
| GET | `/analyses` | stored analyses, newest first; `limit`, `offset`, `language`, `risk_level` |
| GET | `/analyses/stats` | totals across stored analyses |
| GET | `/analysis/{id}` | one stored analysis, exactly as first returned |
| GET | `/analysis/{id}/report` | download as Markdown (`format=markdown`) or JSON |
| DELETE | `/analysis/{id}` | delete a stored analysis |

## Static analysis coverage

CFG and DFG construction covers all five languages: if/else/elif, while,
do-while, C-style and range for loops, break/continue, return, throw/raise,
try/catch/finally, parameters, declarations, plain/compound/destructuring
assignment, and module-level script code. Known limits — `switch` as one
node, flow-insensitive DFG across branches — are documented at the top of
`backend/app/services/cfg_service.py` and `dfg_service.py`.

Detectors cover, per language, the classes listed in
`backend/tests/test_language_corpus.py` (command injection, SQL injection,
code eval, unsafe deserialization, DOM XSS, buffer overflow, format string,
weak crypto, hardcoded secrets). That file is a regression corpus, not a
benchmark; measured real-data results are in `reports/FINAL_EVALUATION.md`.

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
`CODESENTINEL_ML_E2E=1`. 489 tests pass on a CPU-only install.
