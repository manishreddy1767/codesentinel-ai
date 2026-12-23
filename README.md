# CodeSentinel AI

**Version 1.0.0 · Updated 21 December 2026 · [MIT license](LICENSE)**

CodeSentinel AI reviews source code in **13 languages**. Scan a file, directory or ZIP from the command line, or use the web interface and FastAPI service to review findings and export reports. The scanner parses submitted code without executing it.

**Start with [the CLI](#scan-from-the-command-line)** for local checks or CI. **Use [the web app](#run-the-web-app)** for interactive review. Both support static analysis without a GPU, dataset or model checkpoint.

[Languages](#language-coverage) · [API](#api) · [Configuration](#configuration) · [Frozen models](#frozen-models-and-validation-results) · [Verification](#verification) · [Repository guide](#repository-guide)

## Scan from the command line

Use Python 3.12 or later. From the repository root, create a virtual environment with `python -m venv .venv`. Activate it with the command for your shell.

| Shell | Activation command |
| --- | --- |
| PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Bash or Zsh | `source .venv/bin/activate` |

Install the scanner and try it on one file.

```sh
python -m pip install -e .
codesentinel languages
codesentinel scan backend/app/main.py
```

For your own project, replace the example paths with a source directory or ZIP archive.

```sh
codesentinel scan src/ --min-severity medium
codesentinel scan src/ --format sarif -o results.sarif --fail-on high
codesentinel scan app.zip --format markdown -o report.md
codesentinel scan src/ --format json -o findings.json
```

- The default report is plain text. JSON, Markdown and SARIF 2.1.0 are also available.
- `--fail-on high` returns exit code 1 for HIGH or CRITICAL findings. `--min-severity` filters the displayed report independently. Exit code 2 indicates a usage or scan error.
- Check skipped-file counts before interpreting a clean report. The scanner skips unsupported, oversized and non-UTF-8 files and excludes common dependency directories.
- The CLI does not write analysis history to the API database. Treat exported reports as sensitive because findings can include source lines.

### CI and pre-commit

The [GitHub Action](action.yml) produces SARIF. The [repository workflow](.github/workflows/codesentinel-scan.yml) shows the scan and upload steps. For a local checkout, the following steps fit inside a GitHub Actions job.

```yaml
permissions:
  contents: read
  security-events: write
steps:
  - uses: actions/checkout@v4
  - id: scan
    uses: ./
    with:
      paths: backend/app
      fail-on: HIGH
  - uses: github/codeql-action/upload-sarif@v3
    if: always() && steps.scan.outputs.sarif-file != ''
    with:
      sarif_file: ${{ steps.scan.outputs.sarif-file }}
```

The [pre-commit hook](.pre-commit-hooks.yaml) checks staged files. Review a finding before suppressing its line with a `codesentinel: ignore` comment. Reports count suppressed findings.

## Run the web app

### Account access

Create a different random token for each account on a trusted administrator machine. The following command prints a token and its SHA-256 digest. Give the token privately to its owner and save only the digest in server configuration.

```sh
python -c "import hashlib,secrets; t=secrets.token_urlsafe(32); print(t); print(hashlib.sha256(t.encode()).hexdigest())"
```

Set `ACCOUNT_KEY_HASHES` in the environment or a private Compose `.env` file, replacing each placeholder with the corresponding 64-character lowercase digest.

```dotenv
ACCOUNT_KEY_HASHES='{"alice":"<digest for alice>","bob":"<digest for bob>"}'
```

Use Settings → API key or send the token as `X-API-Key` over HTTPS. Named accounts disable shared-key and anonymous access. Each account owns a separate SQLite file under `<DATABASE_PATH>.accounts/`. Keep these files with your backups. Existing single-user history stays separate. Rotate a key by replacing the digest under the same ID and restarting the service. Remove an account to revoke access and never recycle its ID. Keep account mode enabled when revoking the last token by provisioning a replacement administrator first.

### Docker Compose

```sh
docker compose up --build
```

Open the [web interface](http://localhost:8000/ui/), [interactive API docs](http://localhost:8000/docs) or [health check](http://localhost:8000/health). Compose requires account configuration, binds to localhost, stores history in the `codesentinel-data` volume and omits PyTorch by default.

### Local Python environment

After the editable install, use one terminal to serve the API and UI together. Run from the repository root.

**PowerShell**

```powershell
$env:SERVE_FRONTEND = (Resolve-Path .\frontend).Path
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Linux or macOS**

```sh
SERVE_FRONTEND="$PWD/frontend" python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

For API-only development, omit `SERVE_FRONTEND`. To serve the frontend separately, run `python -m http.server 5500 --directory frontend` in a second terminal and open <http://localhost:5500>.

## API

With the server running, submit a small Python example. The request requires `code` and `language`. Set `language` to `auto` to use a recognized filename extension first and source heuristics otherwise. Explicit language names take priority.

```python
import json
from urllib.request import Request, urlopen

payload = {"language": "python", "code": "def add(a, b):\n    return a + b\n"}
request = Request(
    "http://127.0.0.1:8000/analyze",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urlopen(request, timeout=30) as response:
    print(json.load(response))
```

If authentication is enabled, add the `X-API-Key` header or enter the key under **Settings → API connection** in the UI.

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/health` | Check service, storage, parser and model availability |
| GET | `/supported-languages` | Inspect registered languages, extensions and available parsers |
| POST | `/analyze` | Analyze a JSON snippet |
| POST | `/analyze/file` | Upload a source file |
| POST | `/analyze/repository` | Analyze supported files inside a ZIP |
| GET | `/analyses` | Browse history with pagination, language and risk filters |
| GET | `/analyses/stats` | Summarize stored results |
| GET | `/analysis/{id}` | Retrieve a stored result |
| GET | `/analysis/{id}/report` | Export JSON or Markdown |
| DELETE | `/analysis/{id}` | Remove a stored result |

### Configuration

[Application settings](backend/app/config.py) read environment variables and a `.env` file in the working directory. The [Compose file](docker-compose.yml) supplies its own container settings.

| Setting | Default or behavior |
| --- | --- |
| `ACCOUNT_KEY_HASHES` | Required for network, container and proxied deployments. JSON mapping of stable IDs to unique token digests. |
| `API_KEY` | Optional legacy single-user key for direct loopback only when named accounts are absent. Health remains public. Never proxy this mode. |
| `RATE_LIMIT_PER_MINUTE` | 0 locally, 30 in Compose. The limiter uses the client socket address. |
| `CORS_ALLOW_ORIGINS` | Local development origins on ports 3000, 5173 and 5500 |
| `DEBUG` | False. Keep disabled on shared deployments. |
| `DATABASE_PATH` | SQLite history in `data/codesentinel.db` by default |
| `SERVE_FRONTEND` | Optional static directory mounted at `/ui/` |
| `MAX_UPLOAD_BYTES` | 1,000,000 bytes per uploaded file |
| `MAX_ARCHIVE_BYTES` | 20,000,000 bytes per ZIP |
| `MAX_ARCHIVE_ENTRIES` | 10,000 entries including directories and skipped files |
| `MAX_CONCURRENT_SCANS` | 2 active scans per API process. Additional requests receive HTTP 503. |
| `ANALYSIS_TIMEOUT_SECONDS` | 180 seconds for snippet and file analysis after upload, including cold model loading |
| `REPOSITORY_TIMEOUT_SECONDS` | 290 seconds for repository analysis after upload |
| `MAX_REPOSITORY_FILES` | 500 files |
| `MAX_REPOSITORY_TOTAL_BYTES` | 50,000,000 bytes across repository contents |

Protect the database and reports as source-derived data. Behind a reverse proxy, configure per-client limits at the proxy to avoid grouping users under one address.

## Language coverage

The [language registry](backend/app/language_registry.py) maps file extensions and aliases to Tree-sitter grammars, function types, analysis rules and model eligibility. The [regression corpus](backend/tests/test_language_corpus.py) contains representative examples for each language.

| Language | Extensions | Example checks |
| --- | --- | --- |
| C | `.c .h` | Unsafe copies, format strings |
| C++ | `.cpp .cc .cxx .hpp .hh` | Memory operations, command execution |
| Python | `.py` | Dynamic evaluation, unsafe deserialization, disabled TLS verification |
| Java | `.java` | SQL concatenation, object deserialization, hostname verification |
| JavaScript | `.js .mjs .cjs` | Dynamic evaluation, HTML sinks, TLS settings |
| TypeScript | `.ts .tsx .mts .cts` | JavaScript rules with TypeScript or TSX parsing |
| PHP | `.php` | Dynamic includes, shell execution, unsafe deserialization |
| Go | `.go` | SQL formatting, command execution, TLS verification |
| Rust | `.rs` | Unsafe operations, shell commands, certificate checks |
| C# | `.cs` | SQL construction, unsafe serialization, certificate callbacks |
| Ruby | `.rb` | Shell interpolation, unsafe loading, TLS verification |
| Kotlin | `.kt .kts` | SQL templates, JavaScript bridges |
| Swift | `.swift` | Process execution, SQL interpolation, weak cryptography |

### What the graphs capture

The parser produces an **abstract syntax tree (AST)** with source spans. The **control-flow graph (CFG)** records possible execution paths. The **data-flow graph (DFG)** connects variable definitions to uses. The **code property graph (CPG)** combines these representations using source locations.

- **C and C++** use CFG-based reaching definitions and model switch fallthrough, nested switches, breaks, labels and jumps.
- **Python, Java, JavaScript and TypeScript** use reaching definitions within functions. Fixtures cover branch joins, loop back edges, exception handling, Python imports and comprehensions, Java fields and resources, and asynchronous callbacks and closures.
- **Go, Rust, C#, PHP, Ruby, Kotlin and Swift** retain source-order definition linking. Their branch-sensitive data flow is more limited.

Rule and taint checks run separately from graph construction. Findings need human review. Dynamic dispatch, aliases, computed properties, implicit exceptions and asynchronous execution order can obscure flows. A missing graph or skipped file indicates a coverage gap.

See the [multilingual audit](reports/MULTILINGUAL_CPG_AUDIT.md), [verification report](reports/LANGUAGE_GRAPH_VERIFICATION.md) and [graph fixtures](backend/tests/test_language_graph_semantics.py). The [historical CrossVul evaluation](reports/CROSSVUL_EVALUATION.md) documents how often risky API patterns persisted after fixes. It predates the latest rule changes.

## Optional model scores in the scanner

The `capabilities` object in the language catalog and analysis results lists graph types, data-flow mode, static checks and the ML policy. Only C and C++ are eligible for optional scoring. Every other supported language uses static analysis until its ML performance is validated for deployment. A checkpoint cannot opt another language in. Check `ml_prediction.available` for actual scoring status. Repository results carry capabilities per file.

The API defaults to **Hybrid R-GCN V2 epoch 2** for C/C++. Request it in the CLI with `codesentinel scan src/ --ml --format json`. The scanner evaluates each usable function separately. Graph failures stay unscored. Scores never change static findings or the security score.

Install PyTorch and [ML dependencies](backend/requirements-ml.txt) in a source checkout. Supply the frozen primary checkpoint and its sibling `node_types.json`, plus an offline Hugging Face cache for `microsoft/graphcodebert-base` including the tokenizer. The scanner checks the [production manifest](releases/v1.0/production.json) and [validation policy](releases/v1.0/hybrid_policy.json) before scoring.

| Setting | Default |
| --- | --- |
| `ML_ENABLED` | True. Set false for static-only scanning. |
| `ML_BACKEND` | `hybrid`. Legacy `codebert` requires explicit text checkpoint and policy paths. |
| `ML_CHECKPOINT_PATH` | `artifacts/releases/v1.0/primary/best_codebert.pt` |
| `ML_POLICY_PATH` | `releases/v1.0/hybrid_policy.json` |
| `ML_TOKENIZER_PATH` | Optional local tokenizer directory. Hybrid always loads offline. |
| `ML_DEVICE` | `auto` prefers CUDA and falls back to CPU. Use `cpu` to force CPU execution. |
| `ML_MAX_FUNCTIONS` / `ML_REPOSITORY_SECONDS` | 50 functions per file and a 60-second repository scoring budget |

The operating threshold is **0.642432451248169**, selected for recall at a validation FPR of at most 5%. The checkpoint's saved F2 threshold remains unchanged. Precision differences between devices can affect borderline decisions.

- Read `vulnerabilities` for localized rule and taint findings. A low ML score never suppresses these findings. Static severity alone controls CI gates.
- Check `ml_prediction.available` and `model` for actual scoring status, epoch, checkpoint hash and device. A cold service reports `not_loaded` on `/health` until the first eligible request.
- Each entry in `ml_prediction.functions` describes a whole function. Its range identifies the function. The signed `threshold_margin` is the score minus the review threshold. It does not estimate statistical confidence or identify a vulnerable line.
- Inspect `unscored` for extraction and alignment failures, `functions_limited` for the request cap and `truncated` for partial model inputs. A missing score is never a negative prediction.
- In SARIF exports, only static findings become alerts. Optional ML results appear in `runs[].properties.functionReviews`. See the [scanner benchmark](reports/SCANNER_INFERENCE.md) for measured latency and memory usage.

For Docker, build with `WITH_ML=1` and mount the release primary directory at `/srv/artifacts/releases/v1.0/primary` and the Hugging Face cache at `/home/codesentinel/.cache/huggingface`, both read-only. Check the [production audit](reports/HYBRID_PRODUCTION.md) for verification and limitations.

## Frozen models and validation results

**Model training for v1.0 was frozen on 21 December 2026.** The [release manifest](releases/v1.0/manifest.json) records the primary and secondary models. No ensemble or automatic fallback was selected.

| Role | Model | Selected epoch | Validation recall at 5% FPR | Validation PR-AUC |
| --- | --- | ---: | ---: | ---: |
| [Primary](releases/v1.0/primary.json) | Hybrid R-GCN V2 | 2 | 54.64% | 26.53% |
| [Secondary](releases/v1.0/secondary.json) | GATv2 | 2 | 45.17% | 19.51% |

Both runs used seed 42 and selected checkpoints by validation recall at a 5% false-positive rate (FPR), with PR-AUC breaking ties. **The cohorts differ.** Hybrid used expanded v2 graphs and GATv2 used the original pipeline. The table cannot establish a head-to-head improvement. The frozen graph models have no reported test-split evaluation.

### Interpreting the primary model

The Hybrid combines GraphCodeBERT with a two-layer relational graph convolutional network. It trained on 158,005 aligned PrimeVul functions, including 4,515 positives. Training stopped after epoch 5 and restored epoch 2.

| Validation operating point | Threshold | Actual FPR | Precision | Recall | F2 | Full-source recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Empirical 5% FPR budget | 0.642432451248169 | 4.97% | 25.67% | 54.64% | 44.58% | 36.12% |
| Saved F2 threshold | 0.63 | 5.84% | 24.57% | 60.55% | 46.83% | 40.03% |

At the 5% budget, Hybrid detected **259 of 474 scored positives** and flagged 750 negatives. Another 243 positive functions were excluded from scoring. Counting them as misses gives **259 of 717 positives**, or **36.12% full-source recall**. The pooled threshold also flagged 262 of 265 negatives with more than 1,024 original nodes. Review project and graph-size effects before choosing an operating threshold.

Read the [training report](reports/hybrid_v2_results/README.md) for epoch metrics and cohort comparisons, and the [release notes](releases/v1.0/README.md) for dependencies, thresholds and known limitations.

### Artifact integrity

Release metadata is tracked in Git. The local checkpoint copies under `artifacts/releases/v1.0/` are Git-ignored and must be transferred separately. With those copies present, verify SHA-256 fingerprints from the repository root.

```sh
python -B releases/v1.0/verify.py
```

Verification reads files without loading datasets or running inference. Graph inference requires compatible vocabularies, 34 directed relations and 773 node features. Hybrid also depends on matching tokenization and chunk settings. Preserve the original and release artifacts. The workspace training guard applies to launchers, resume commands and trainer runs.

## Verification

For development, use the [development requirements](backend/requirements-dev.txt), which include ML and application dependencies. The following CPU setup runs targeted checks without training.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r backend/requirements-dev.txt
python -m pytest -q backend/tests/test_multilingual_registry.py backend/tests/test_language_graph_semantics.py
python -m pytest -q backend/tests/test_language_corpus.py backend/tests/test_cli.py backend/tests/test_api.py
git diff --check
```

The [21 December verification run](reports/LANGUAGE_GRAPH_VERIFICATION.md) covered a broader set of graph, API, CLI, model compatibility and language tests. It recorded **1,054 passes and one skipped opt-in model test**. These are regression results. They do not measure vulnerability detection accuracy.

## Repository guide

| Path | Contents |
| --- | --- |
| [backend/app](backend/app/) | FastAPI routes, CLI, parsers, graph builders, rules, scoring and persistence |
| [backend/ml](backend/ml/) | Graph extraction, feature caches, datasets, models and evaluation |
| [backend/tests](backend/tests/) | Synthetic fixtures, regression tests and integration checks |
| [frontend](frontend/) | Browser UI and JavaScript modules |
| [releases/v1.0](releases/v1.0/) | Frozen model metadata, configurations and fingerprint verification |
| [reports](reports/) | Evaluation evidence, dataset cards, audits and limitations |
| [research](research/README.md) | Experiment archive and reproducibility guide |
| [data](data/README.md) | Local dataset and artifact guidance |
| [scripts](scripts/) | Maintenance and verification utilities |

For historical context, see the [architecture guide](docs/ARCHITECTURE.md), [earlier CodeBERT evaluation](reports/FINAL_EVALUATION.md) and [change log](CHANGELOG.md). Use the release manifest for the current frozen model identities.
