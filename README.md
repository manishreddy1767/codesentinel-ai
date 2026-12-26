<img src="frontend/assets/2eda700e-fe8b-47e8-b565-3489647a6bcb.png" width="84" alt="CodeSentinel logo">

# CodeSentinel AI

**Source security analysis for 13 languages, with optional function-level machine learning for C and C++.** Scan a snippet, file, directory or repository archive. Review localized findings in the browser, integrate the HTTP API, or gate a build with SARIF from the CLI.

CodeSentinel combines two kinds of evidence. A static finding points to a construct a reviewer can inspect, such as a copy into a fixed buffer. A learned score ranks an entire function using its text and program graph. The two can disagree. The scanner keeps them separate so reviewers can see both the evidence and the gaps in coverage.

| v1.0 status | What is available |
| --- | --- |
| Static scanner | Runs locally without model weights, training data or a GPU |
| Production ML | Frozen Hybrid R-GCN V2, epoch 2. Requires separately provisioned assets. C/C++ only |
| Secondary research model | GATv2, epoch 2. No automatic ensemble or fallback to this checkpoint |
| Interfaces | Browser dashboard, FastAPI, local CLI, pre-commit hook and GitHub Action |
| Evaluation | Validation selected the operating point. The archived held-out result covers 17,094 of 22,690 functions. [Interpret the denominators](#held-out-results) before comparing scores. |

> **Review every alert and coverage gap.** On the [synthetic C/C++ fixtures](#what-the-fixtures-caught), Hybrid R-GCN V2 had **0% recall** (0 of 18 scored positives). The archived PrimeVul evaluation found 133 of 687 source positives (19.36%). These populations differ. A clean result cannot certify safety.

## Contents

- [Quick start](#quick-start)
- [Using the dashboard](#using-the-dashboard)
- [Language support](#language-support)
- [System architecture](#system-architecture)
- [Command line and automation](#command-line-and-automation)
- [HTTP API](#http-api)
- [Accounts and deployment](#accounts-and-deployment)
- [Deployment verification](#deployment-verification)
- [Model provisioning](#model-provisioning)
- [Learning architecture](#learning-architecture)
- [Datasets and coverage](#datasets-and-coverage)
- [Research history](#research-history)
- [Production validation](#production-validation)
- [Held-out results](#held-out-results)
- [Benchmarks and detection checks](#benchmarks-and-detection-checks)
- [Storage and archival](#storage-and-archival)
- [Testing and continuous integration](#testing-and-continuous-integration)
- [Repository guide](#repository-guide)
- [Troubleshooting and FAQ](#troubleshooting-and-faq)
- [Roadmap](#roadmap)
- [References and contributions](#references-and-contributions)
- [License](#license)

## Quick start

From the repository root, use Python 3.12 or newer. The CI matrix uses Python 3.14. Create a fresh virtual environment, then activate it with the command for your shell.

```sh
python -m venv .venv
```

| Shell | Command |
| --- | --- |
| PowerShell | `.\.venv\Scripts\Activate.ps1` |
| Bash or Zsh | `source .venv/bin/activate` |

```sh
python -m pip install -r backend/requirements-app.txt
python -m pip install -e .
codesentinel --version
codesentinel languages
codesentinel scan backend/app/main.py
```

For a private, local browser session, set the frontend directory and start one server. These examples explicitly select static analysis. See [model provisioning](#model-provisioning) before enabling ML.

**PowerShell**

```powershell
$env:SERVE_FRONTEND = (Resolve-Path .\frontend).Path
$env:ML_ENABLED = "false"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Bash or Zsh**

```sh
SERVE_FRONTEND="$PWD/frontend" ML_ENABLED=false python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/ui/`. Check `/health` and try `/docs` for interactive requests. The API root returns JSON. Stop Uvicorn with Ctrl+C. Configure [named accounts](#accounts-and-deployment) before sharing a server, enabling a proxy or running Compose.

## Using the dashboard

1. Start at the [landing page](frontend/index.html) and open the dashboard. Under **Settings → API connection**, select the intended backend and enter your access key if required. The application uses API keys without a separate password sign-in page.
2. Open **Analyze Code**, paste source or upload a UTF-8 file. Supply a filename or select the language explicitly for ambiguous snippets and headers. Check the detected language and parser availability.
3. Use **Repository Analysis** for a ZIP of source files. Review file-level results, skipped entries, parser warnings and limits before interpreting aggregate counts. Use the CLI for a local directory.
4. In **Analysis Results**, review severity, rule, location and any source or flow evidence. Open **Vulnerability Details** for remediation context. Review any C/C++ function scores separately. An unavailable score means the function was unassessed by ML.
5. Use **History** to find previous scans, **Reports** to export results and **Settings** to manage the connection. Restrict access to downloads and remove sensitive history when it is no longer required.

![CodeSentinel dashboard with scan summary and recent analyses](docs/images/dashboard-1440.png)

![Analysis results showing the static security assessment and review controls](docs/images/analysis-results-1440.png)

These existing desktop captures show local QA data in static mode. Their counts illustrate the interface and do not measure model accuracy.

## Language support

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

**C and C++** support static analysis and optional ML. **All eleven other languages** use static analysis only. Inspect `capabilities` for the registered graph types, data-flow mode and scoring policy, then check `ml_prediction.available` for actual inference. Repository results expose capabilities per file. A new checkpoint alone cannot enable another language.

The parser produces an **abstract syntax tree (AST)** with source spans. The **control-flow graph (CFG)** records possible execution paths. The **data-flow graph (DFG)** connects variable definitions to uses. The **code property graph (CPG)** combines these representations using source locations.

- **C and C++** use CFG-based reaching definitions and model switch fallthrough, nested switches, breaks, labels and jumps.
- **Python, Java, JavaScript and TypeScript** use reaching definitions within functions. Fixtures cover branch joins, loop back edges, exception handling, Python imports and comprehensions, Java fields and resources, and asynchronous callbacks and closures.
- **Go, Rust, C#, PHP, Ruby, Kotlin and Swift** retain source-order definition linking. Their branch-sensitive data flow is more limited.

Rule and taint checks run separately from graph construction. Findings need human review. Dynamic dispatch, aliases, computed properties, implicit exceptions and asynchronous execution order can obscure flows. A missing graph or skipped file indicates a coverage gap.

See the [multilingual audit](reports/MULTILINGUAL_CPG_AUDIT.md), [verification report](reports/LANGUAGE_GRAPH_VERIFICATION.md) and [graph fixtures](backend/tests/test_language_graph_semantics.py). The [historical CrossVul evaluation](reports/CROSSVUL_EVALUATION.md) documents how often risky API patterns persisted after fixes. It predates the latest rule changes.

## System architecture

```mermaid
flowchart TD
    Web["Browser dashboard"] --> API["FastAPI: credentials and input limits"]
    Client["API clients"] --> API
    API --> Worker["Bounded scan worker"]
    Worker --> Scan["Shared scanner"]
    CLI["CLI, hook and GitHub Action"] --> Scan
    Scan --> Registry["Language registry and Tree-sitter"]
    Registry --> Rules["Static rules, graphs and taint analysis"]
    Registry --> Gate{"Eligible C/C++ and ML enabled?"}
    Gate -->|Yes| Model["Offline Hybrid R-GCN V2"]
    Gate -->|No| Status["Static-only status"]
    Model --> Output["Result with separate coverage and predictions"]
    Status --> Output
    Rules --> Output
    Output --> History["API history in account SQLite database"]
    Output --> Export["CLI text, Markdown, JSON or SARIF"]
```

| Layer | Components | Responsibility |
| --- | --- | --- |
| Browser | HTML, CSS, JavaScript modules, Fetch, session storage | [Shared navigation, rendering and API clients](frontend/assets/js). Served as static files without a frontend build |
| HTTP | Python, FastAPI, Uvicorn, Pydantic, pydantic-settings, python-multipart | [Application](backend/app/main.py), request schemas, uploads, configuration and OpenAPI |
| Analysis | Tree-sitter and language grammars, Python graph and rule services | [Parsing, control and data flow, findings, confidence and reporting](backend/app/services) |
| Storage and execution | SQLite, filesystem, Python worker processes | Account histories, local model artifacts and bounded API execution |
| ML | PyTorch, PyTorch Geometric, Hugging Face Transformers, NumPy | Graph batching, text encoding, relational message passing and inference |
| Research | SciPy, scikit-learn, Optuna, tqdm, file locks | Evaluation, search, progress and reusable feature caches |
| Delivery | setuptools, Docker, Compose, GitHub Actions, pre-commit | Local installation, container deployment and static gates |
| Quality | Ruff, pytest, HTTPX, Node.js, Playwright with Chromium | Lint, service and model regressions, JavaScript syntax and browser flows |

See [packaging](pyproject.toml), [application pins](backend/requirements-app.txt), [ML pins](backend/requirements-ml.txt) and [development dependencies](backend/requirements.txt) for exact dependencies. Install the PyTorch build separately for the target device.

### How the graphs inform review

The [CFG builder](backend/app/services/cfg_service.py) follows branches, loop exits and jumps. At a join, more than one assignment may reach a use. A reassignment replaces earlier definitions on that path. The [CPG builder](backend/app/services/cpg_service.py) connects syntax to execution nodes using spans, including indexed fallback lookup. DEF-USE edges let reviewers trace values across statements. A potential path does not prove runtime reachability.

The [analyzer](backend/app/services/analyzer.py) combines localized rule and flow evidence, filters comments, deduplicates findings and associates relevant graph locations. Review the confidence and CWE where supplied. The [risk service](backend/app/services/risk_service.py) starts at 100 and deducts 30 per critical, 15 per high, 7 per medium and 3 per low finding, with a floor of zero. **Higher is better**. Scores of 90–100 are LOW risk, 70–89 MEDIUM, 40–69 HIGH and 0–39 CRITICAL. ML scores do not change these bands.

## Command line and automation

```sh
codesentinel scan --help
codesentinel scan backend/app frontend --exclude "**/vendor/**" --min-severity medium
codesentinel scan backend/app/main.py --language python --format json -o findings.json
codesentinel scan app.zip --format markdown -o report.md
codesentinel scan src/ --format sarif -o results.sarif --fail-on high
codesentinel scan src/ --ml --format json
```

Substitute your own `app.zip` or `src/`. The [CLI](backend/app/cli.py) runs locally and leaves API history untouched.

| Option | Meaning |
| --- | --- |
| `PATH [PATH ...]` | Files, directories and ZIP archives. Check skips for unsupported extensions, dependencies, encoding and size limits. |
| `--exclude GLOB` | Repeat for multiple path patterns |
| `--language NAME` | Override extension detection for a known language |
| `--min-severity LEVEL` | Display filter starting at INFO by default |
| `--fail-on LEVEL` | Fail on LOW, MEDIUM, HIGH or CRITICAL and above, independently of the display filter |
| `--format` and `-o` or `--output` | Text to stdout by default, or JSON, Markdown or SARIF 2.1.0 |
| `--ml` | Request optional function scoring for eligible languages |

Exit **0** indicates the scan passed the configured gate, **1** indicates a severity gate failure and **2** indicates usage or scan errors. Inspect partial coverage even after exit 0. Use `codesentinel: ignore` comments only for reviewed exceptions and check suppression counts.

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

The [pre-commit hook](.pre-commit-hooks.yaml) uses the `codesentinel` hook ID. Its HIGH gate runs on staged files. Keep a repository-wide CI check as well.

## HTTP API

The [route implementations](backend/app/api) and running `/openapi.json` define the wire contract. `GET /` and `GET /health` provide service information. Interactive documentation lives at `/docs` and `/redoc`. The UI is mounted at `/ui/` when configured. Use the following application routes with `X-API-Key` in account mode.

| Method and path | Input and result |
| --- | --- |
| `GET /supported-languages` | Catalog, aliases, extensions, parser availability and capabilities |
| `POST /analyze` | JSON with `code` (1–1,000,000 characters), `language` (including `auto`) and optional `filename` up to 255 characters. Unknown fields are rejected. |
| `POST /analyze/file` | Multipart `file` and optional `language` override |
| `POST /analyze/repository` | Multipart `file` containing a ZIP. Review per-file status and skips. |
| `GET /analyses` | History. `limit` defaults to 50 (1–200), `offset` to 0. Optional `language` and `risk_level` filters |
| `GET /analyses/stats` | Summary for the current history |
| `GET /analysis/{analysis_id}` | Retrieve one saved analysis |
| `GET /analysis/{analysis_id}/report` | Export with `format=markdown` (default) or `format=json` |
| `DELETE /analysis/{analysis_id}` | Delete an owned record. Success returns HTTP 204. |

**Example requests** for Bash with the account token already supplied in `CS_KEY`. Omit the header for unkeyed direct loopback. Use your own `app.zip`. Run the examples in the same shell and set `ID` to the `analysis_id` from a successful response before exporting a report.

```bash
base=http://127.0.0.1:8000
curl -fsS "$base/health"
curl -fsS -H "X-API-Key: $CS_KEY" "$base/supported-languages"
curl -fsS -H "X-API-Key: $CS_KEY" -H 'Content-Type: application/json' \
  -d '{"language":"auto","filename":"demo.c","code":"int square(int n) { return n * n; }"}' "$base/analyze"
curl -fsS -H "X-API-Key: $CS_KEY" -F file=@backend/app/main.py "$base/analyze/file"
curl -fsS -H "X-API-Key: $CS_KEY" -F file=@app.zip "$base/analyze/repository"
curl -fsS -H "X-API-Key: $CS_KEY" "$base/analyses?limit=10&offset=0"
: "${ID:?Set ID to a saved analysis_id first}"
curl -fsS -H "X-API-Key: $CS_KEY" "$base/analysis/$ID/report?format=json" -o result.json
```

Handle HTTP 400/422 by checking encoding, format and schema, 401/403 by checking credentials and access mode, 404 by checking ID and ownership, and 413 by reducing input size. Respect rate limits (429) and worker backpressure (503). A 504 means analysis exceeded its deadline. Investigate server logs for 500 errors without logging source or tokens.

## Accounts and deployment

Create a different random token for each account on a trusted administrator machine. The following command prints a token and its SHA-256 digest. Give the token privately to its owner and save only the digest in server configuration.

```sh
python -c "import hashlib,secrets; t=secrets.token_urlsafe(32); print(t); print(hashlib.sha256(t.encode()).hexdigest())"
```

Set `ACCOUNT_KEY_HASHES` in the environment or a private Compose `.env` file, replacing each placeholder with the corresponding 64-character lowercase digest.

```dotenv
ACCOUNT_KEY_HASHES='{"alice":"<digest for alice>","bob":"<digest for bob>"}'
```

Use Settings → API key or send the token as `X-API-Key` over HTTPS. Named accounts disable shared-key and anonymous access. Each account owns a separate SQLite file under `<DATABASE_PATH>.accounts/`. Keep these files with your backups. Existing single-user history stays separate. Rotate a key by replacing the digest under the same ID and restarting the service. Remove an account to revoke access and never recycle its ID. Keep account mode enabled when revoking the last token by provisioning a replacement administrator first.

Use stable IDs of 1–64 letters, digits, underscores or hyphens. Treat the token like a password. SHA-256 here verifies a high-entropy random key. There is no password enrollment, automatic token expiration or user-facing role administration. The browser uses tab-scoped session storage for connection credentials. Close shared sessions and rotate exposed keys. Never expose anonymous or legacy loopback access through a proxy.

### Container deployment

After configuring `ACCOUNT_KEY_HASHES`, run `docker compose up --build`. Open `http://127.0.0.1:8000/ui/`. Use `docker compose logs codesentinel` for diagnostics and `docker compose down` to stop. Preserve the `codesentinel-data` volume including account databases.

The [Dockerfile](Dockerfile) runs as UID 10001, serves `/srv/frontend` and stores history under `/srv/data`. [Compose](docker-compose.yml) binds the host loopback interface. Its default build argument `WITH_ML=0` omits PyTorch even though ML is enabled in the environment. For CPU scoring, override the build argument to `"1"` in a private Compose override, mount the primary directory at `/srv/artifacts/releases/v1.0/primary` and the populated Hugging Face cache at a readable `HF_HOME`, both read-only. Rebuild and verify actual predictions. A healthy HTTP response alone cannot establish ML readiness.

Use HTTPS at the boundary. Restrict accepted origins and request sizes, set upstream timeouts to allow upload and analysis, and enforce per-client rate limits there. Back up databases and keep manifests and model files read-only. Do not serve the repository root as the frontend.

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

### Security boundaries

- Authentication precedes expensive request parsing. Account IDs select isolated SQLite paths. History, statistics, retrieval, export and deletion use that scope. Stable IDs retain ownership through key rotation.
- Source is parsed as data. The scanner does not execute submissions, run repository builds or install submitted dependencies. ZIP processing checks paths, links, size and entry counts, accepts stored or deflated content and avoids unpacking arbitrary paths to disk.
- API scans use bounded, terminable worker processes. A timed-out worker is terminated and reaped before its slot is reused. Timeouts apply after upload parsing. Additional API processes multiply capacity, RAM and potential GPU allocations. Set OS or container limits for hard resource isolation.
- Treat source excerpts, history, cached browser results, SARIF and exported reports as confidential. Redaction cannot guarantee that every secret is removed. Key storage remains exposed to scripts running in the same origin.
- **Residual dependency risk.** The [security audit](reports/SECURITY_AUDIT.md) records high-severity Transformers advisory GHSA-p9cj-vqc4-6qf6 (CVE-2026-145808). The supported offline scanner does not expose the affected Transformers serving endpoints. Do not run the separate serving interface. Version 5.25.0 failed the frozen pipeline fingerprint check on CPU and CUDA. The retained 5.24.1 pin needs a compatible, reverified upgrade. The dependency itself remains unpatched.

## Deployment verification

[Deployment checks on 26 December 2026](reports/DEPLOYMENT_VERIFICATION.md) used isolated accounts and temporary SQLite storage on Windows. The [V1.0 changelog](CHANGELOG.md) summarizes changes since the original release.

| Scenario | Verified outcome |
| --- | --- |
| Native CPU and CUDA | Frozen epoch 2 produced real C/C++ scores. Both device checks passed again after cache cleanup. |
| Access and restart | Anonymous history access returned 401. A second account received 404 on read, export and delete. The owner retrieved the stored record after process replacement. |
| Missing weights | A missing checkpoint preserved static findings. Health listed the missing file and the scan reported ML unavailable. |
| CPU fallback | With CUDA hidden, automatic device selection scored on CPU. A synthetic out-of-memory test covered retry logic. No physical GPU exhaustion was induced. |
| Worker recovery | With a deliberately shortened three-second deadline, the API returned 504, saved no partial history and stored the next scan. |
| Default Docker image | The [CI smoke job](https://github.com/manishreddy1767/codesentinel-ai/actions/runs/51505172860/job/159173185124) built and started the non-root image, checked parsers and UI, rejected an unauthenticated request and stored an authenticated PHP scan. |

**Docker ML deployment is unverified.** Docker and Podman were unavailable locally. Compose startup, read-only model mounts, CPU image inference, GPU passthrough and history persistence across container recreation still need live checks. Verify storage and parser health, then submit an eligible function and inspect the device and checkpoint identity. HTTP 200 alone does not establish scoring readiness.

The [security audit](reports/SECURITY_AUDIT.md) leaves the [Transformers serving advisory](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6) open. Keep the separate serving interface disabled. Reverse proxy behavior, sustained load and disaster recovery also remain unverified.

## Model provisioning

A public source checkout is sufficient for static scans. The [release directory](releases/v1.0) contains metadata and verification code. **Git does not distribute the trained weights, the paired vocabulary or the cached encoder.** Obtain the matching offline bundle from a trusted release custodian. There is no supported model upload API.

1. In the activated environment install the matching PyTorch build (the benchmark environment used 2.14.1 with CUDA 13.0), then `python -m pip install -r backend/requirements-ml.txt`. A CPU-only PyTorch build supports CPU inference. Check the device with `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.
2. Restore the paths below relative to the repository root. Provide the complete offline `microsoft/graphcodebert-base` encoder and tokenizer cache accessible to the service identity. The historical filename `best_codebert.pt` contains a hybrid checkpoint in the primary directory.
3. For a complete release including secondary files, run `python -B releases/v1.0/verify.py` to compare release hashes without running a model. For primary-only deployments compare the files to [production.json](releases/v1.0/production.json). Protect the trusted copy of this manifest separately.
4. Set `ML_ENABLED=true`, restart the API and submit a complete C/C++ function. For the CLI use `codesentinel scan example.c --ml --format json`. Inspect actual scoring status, device, epoch and hash. Keep the static result if the assets or graph are unavailable.

| Asset | Role and size |
| --- | --- |
| `artifacts/releases/v1.0/primary/best_codebert.pt` | Production Hybrid R-GCN V2, 501,188,410 bytes |
| `artifacts/releases/v1.0/primary/node_types.json` | Training vocabulary, 3,703 bytes |
| [Production manifest](releases/v1.0/production.json) and [hybrid policy](releases/v1.0/hybrid_policy.json) | Architecture, preprocessing, relations, digests, validation source and exact decision rule |
| Offline Hugging Face cache | Required for semantic features and tokenization. The six visible files in the audited snapshot total 500,202,410 bytes. Preserve refs and blobs too. |
| `artifacts/releases/v1.0/secondary/` | GATv2 checkpoint (838,971 bytes) and sibling vocabulary. Required for full release verification, optional for serving the primary |

The [minimum production inventory](reports/STORAGE_AUDIT.md#minimum-production-handoff) totals **1,001,398,232 bytes** for the checkpoint, vocabulary, two production JSON files and six encoder files. Budget separately for application code, Python packages, cache metadata, writable account storage and backups. Preserve the entire database parent directory. The secondary release is needed only for complete release verification and research.

| ML setting | Default and behavior |
| --- | --- |
| `ML_ENABLED` | True. Set false for static-only scanning. |
| `ML_BACKEND` | `hybrid`. Legacy `codebert` requires explicit text checkpoint and policy paths. |
| `ML_CHECKPOINT_PATH` | `artifacts/releases/v1.0/primary/best_codebert.pt` |
| `ML_POLICY_PATH` | `releases/v1.0/hybrid_policy.json` |
| `ML_TOKENIZER_PATH` | Optional local tokenizer directory. Hybrid always loads offline. |
| `ML_DEVICE` | `auto` prefers CUDA and falls back to CPU. Use `cpu` to force CPU execution. |
| `ML_MAX_FUNCTIONS` / `ML_REPOSITORY_SECONDS` | 50 functions per file and a 60-second repository scoring budget |

`ML_OFFLINE` defaults to true and `ML_BATCH_SIZE` to 4. Hybrid loading stays offline. Changing backend, cache or tokenizer paths cannot authorize a mismatched release. The [production verification report](reports/HYBRID_PRODUCTION.md) records fingerprint checks and the distinction between offline feature generation and request-time processing.

The [scanner loader](backend/app/services/ml_service.py) checks the release and vocabulary before passing a verified stream to the [hybrid predictor](backend/ml/hybrid_inference.py). Weights-only loading temporarily allows the NumPy types required for the saved random state. The predictor checks the architecture and epoch against the manifest. Offline training loaders have a different trust boundary. Never direct them at user-provided checkpoints.

Both branches use the same DFG-guided chunks. The classifier uses BF16 autocast on compatible CUDA devices and applies sigmoid in FP32. CPU inference promotes verified FP16 encoder weights to FP32 and uses smaller chunk batches. Small numerical differences can change decisions close to the cutoff.

### Decision policy

**Flag for review when sigmoid(logit) ≥ 0.642432451248169.** The cutoff was chosen on validation to maximize recall under a 5% false-positive budget. Scores tied at the cutoff move together. The saved F2 cutoff of 0.63 would yield 60.55% recall at 5.84% FPR on that validation cohort, exceeding the budget. Neither the score nor its distance from threshold is a calibrated probability of exploitation.

- Read `vulnerabilities` for localized rule and taint findings. A low ML score never suppresses these findings. Static severity alone controls CI gates.
- Check `ml_prediction.available` and `model` for actual scoring status, epoch, checkpoint hash and device. A cold service reports `not_loaded` on `/health` until the first eligible request.
- Each entry in `ml_prediction.functions` describes a whole function. Its range identifies the function. The signed `threshold_margin` is the score minus the review threshold. It does not estimate statistical confidence or identify a vulnerable line.
- Inspect `unscored` for extraction and alignment failures, `functions_limited` for the request cap and `truncated` for partial model inputs. A missing score is never a negative prediction.
- In SARIF exports, only static findings become alerts. Optional ML results appear in `runs[].properties.functionReviews`. See the [scanner benchmark](reports/SCANNER_INFERENCE.md) for measured latency and memory usage.

## Learning architecture

```mermaid
flowchart TD
    F["Function ID and source bytes"] --> P["Parse and validate CPG v2"]
    P -->|Accepted| G["Coarsen, prune, encode relations"]
    P -->|Rejected| X["Record unscored function"]
    F --> T["GraphCodeBERT tokenizer and overlapping chunks"]
    T --> E["Frozen token embeddings"]
    E --> A["Visible token means aligned to node spans"]
    G --> N["Five structural features"]
    N --> B["PyG graph with 773 features per node"]
    A --> B
    B --> R["Two relational layers and mean pooling"]
    B --> V["Separate research GATv2 classifier"]
    T --> H["Hybrid text encoder: chunk CLS and mean"]
    H --> C["Concatenate 768 text and 128 graph features"]
    R --> C
    C --> S["Dropout, linear head, sigmoid and validation policy"]
```

### Graphs, tokens and feature integrity

1. [Extraction](backend/ml/graphs/extraction.py) accepts a usable function with source mappings. The [schema](backend/ml/graphs/schema.py) preserves function ID, language, split, label, typed node IDs, spans and edge endpoints. Extraction failures have their own records.
2. [Statement coarsening](backend/ml/graphs/coarsening.py) maps fine-grained syntax into statement representatives. [Deterministic pruning](backend/ml/graphs/pruning.py) limits each graph to 512 nodes and 2,048 edges before reverse edges. Validate remapped references and retain truncation metadata. These limits differ from training batch budgets.
3. [Relation encoding](backend/ml/graphs/relations.py) uses IDs 0–16 for AST, CFG variants, DEF_USE and the AST bridges. Reverse relations have their own IDs 17–33. This preserves direction and distinguishes case, fallthrough, goto, exceptional and ordinary flow.
4. [GraphCodeBERT chunking](backend/ml/embeddings/graphcodebert_chunking.py) allows up to eight 512-token chunks with overlap 128. Token offsets and UTF-8 byte spans must agree across Unicode, overlapping chunks and truncated regions. Mean-pool visible contextual tokens in FP32 and round through FP16. A node without visible tokens gets a zero semantic vector. This differs from rejecting an entire malformed graph.
5. [Node features](backend/ml/graphs/features.py) combine 768 semantic values with node type from a training-only vocabulary, AST depth, in-degree, out-degree and span length. An unknown-type ID handles unseen types. Labels, split and function IDs are metadata, never node features.
6. [Shards](backend/ml/graphs/shards.py) and [lazy PyG loading](backend/ml/graphs/pyg_dataset.py) avoid keeping the corpus in memory. Each graph provides `x`, `edge_index`, `edge_type`, `y` and function identity. [Batching](backend/ml/graphs/batching.py) bounds total nodes and edges. Text and graph loaders join by ID and check split and label agreement. Inference discards placeholder labels.

### Classifiers and fusion

| Architecture | Mechanism | Role |
| --- | --- | --- |
| CodeBERT | Text-only sequence classification | Historical baseline and explicit legacy path |
| [Hierarchical GraphCodeBERT](backend/ml/models/graphcodebert_classifier.py) | One 768-wide CLS vector per chunk, then a mean over chunks per function | Standalone text experiment and hybrid text branch |
| [GATv2](backend/ml/models/gatv2_classifier.py) | Project to 128 channels, two residual edge-aware attention layers with four heads, layer normalization, dropout and graph pooling | Secondary standalone graph model |
| [R-GCN](backend/ml/models/rgcn_classifier.py) | Project to 128, aggregate neighbors by relation with mean aggregation, two residual normalized layers and graph pooling | Standalone graph experiments and primary graph branch |
| [Hybrid](backend/ml/models/hybrid_classifier.py) | Join the text representation with the 128-wide graph representation and classify the resulting 896 values with a shared head | Hybrid GATv2 and Hybrid R-GCN experiments. The release uses R-GCN, mean pooling and dropout 0.2. |

The graph feature encoder was frozen during cache generation. The hybrid text branch could be fine-tuned during training. All production parameters are now frozen. Mean, max and attention readouts and structural-only inputs are research options. Changing the input width or the relation vocabulary breaks compatibility.

## Datasets and coverage

```mermaid
flowchart LR
    Source["PrimeVul project assignments"] --> Train["Training functions"]
    Source --> Valid["Validation functions"]
    Source --> Test["Held-out functions"]
    Train --> Vocab["Fit node vocabulary"]
    Vocab --> Fit["Train on aligned graphs and text"]
    Train --> Fit
    Fit --> Select["Choose epoch and cutoff"]
    Valid --> Select
    Select --> Release["Freeze weights, transforms and policy"]
    Release --> Evaluate["Evaluate fixed policy"]
    Test --> Evaluate
```

### PrimeVul

PrimeVul supplies function-level C/C++ labels. The [original dataset card](reports/DATASET_CARD.md) records source and cleaning history. The later graph experiments use **project-disjoint** data. Do not assume earlier cleaned text splits and later graph splits share the same test cases.

| Development split | Source projects | Functions (positive) | Original graphs | V2 graphs (positive) | Recovered (positive) | V2 coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 630 | 180,849 (5,564) | 151,053 | 158,005 (4,515) | 6,952 (349) | 87.37% |
| Validation | 41 | 22,381 (717) | 14,876 | 15,567 (474) | 691 (29) | 69.55% |

The [extraction audit](reports/cpg_audit_v2/README.md) replayed 203,230 development rows without losing a prior success. Naming a preprocessor newline terminal recovered 3,695 graphs. Narrow annotation retries recovered 3,948 more by masking only recognized byte ranges while preserving offsets. Ambiguous or incomplete functions still fail. Six training projects have no retained graphs.

The [v2 migration](reports/primevul_v2/README.md) checked project and ID separation, deterministic manifest hashes and source order. Each row links source and graph hashes, label, project, split and indices. Vocabulary fitting uses training graphs alone. Exact cache reuse required matching ID, split, graph, source, model, tokenizer, configuration and payload checksums. **144,313** records qualified and **29,259** needed regeneration. Validation examples remained outside fitting. Project separation cannot by itself exclude all cloned code.

| V2 store | Nodes | Edges before reverse | Nodes aligned | Guided truncations | Graphs pruned | Cache DB GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 12,680,052 | 19,269,786 | 91.14% | 2,926 | 2,642 | 19.802 |
| Validation | 1,548,796 | 2,283,763 | 84.93% | 830 | 760 | 2.410 |

### CrossVul

[CrossVul v2](reports/CROSSVUL_V2.md) is a separate multilingual research corpus derived from Zenodo record 4734050 (CC BY 4.0). Before-fix functions overlapping edits are proxy positives and after-fix functions are proxy negatives. A patch may include unrelated edits or leave risky constructs intact.

The builder canonicalized owner/repository identities, checked historical split assignments, quarantined conflicts across project, commit, CVE, exact hash and whitespace-normalized hash, then retained one eligible copy per normalized hash. Of **88,001** candidates, **77,703** were quarantined. The retained 309 projects and 331 commit IDs passed the reported isolation checks. Same-role reuse across versions was permitted. Old holdouts therefore have prior exposure. Renamed repositories, forks and meaningful whitespace remain limitations.

| Language | Train | Validation | Test | Graphs | Failed | Unknown / nodes |
|---|---:|---:|---:|---:|---:|---:|
| csharp | 787 (79) | 324 (17) | 23 (5) | 1026 | 108 | 7 / 39152 |
| go | 437 (29) | 6 (1) | 155 (12) | 598 | 0 | 2 / 47105 |
| java | 1573 (83) | 142 (1) | 95 (4) | 1725 | 85 | 0 / 67243 |
| javascript | 755 (46) | 65 (8) | 115 (6) | 753 | 182 | 2 / 45357 |
| php | 1318 (88) | 233 (30) | 213 (24) | 797 | 967 | 8 / 61888 |
| python | 2276 (128) | 266 (6) | 51 (6) | 2593 | 0 | 0 / 119134 |
| ruby | 902 (46) | 3 (1) | 31 (2) | 936 | 0 | 0 / 22208 |
| rust | 215 (26) | 82 (1) | 11 (1) | 308 | 0 | 29 / 10991 |
| typescript | 153 (26) | 42 (5) | 25 (5) | 75 | 145 | 0 / 4067 |
| Total | 8416 (551) | 1163 (70) | 719 (65) | 8811 | 1487 | 48 / 417145 |

Split cells show functions (positives). The train, validation and test partitions have 246, 31 and 32 projects respectively. Graph coverage was **85.56%**. The separate multilingual vocabulary used 7,201 successful training graphs and learned 310 entries plus unknown ID 0. All five TypeScript validation positives lacked graphs. A low unknown-type rate on successful graphs cannot measure this loss. See the [earlier graph audit](reports/CROSSVUL_GRAPH_AUDIT.md) for context. These experiments do not establish multilingual ML readiness.

## Research history

### Text baseline

The [early ML report](backend/ml/FINAL_ML_REPORT.md) separates synthetic pipeline checks from the first PrimeVul runs. The [completed text experiment](reports/FINAL_EVALUATION.md) used an RTX 3050 Laptop with 4 GB VRAM, 61,050 training functions including all 5,550 positives, 10 negatives per positive and natural validation prevalence (699/25,430). AdamW ran 45,792 steps at peak LR 1.827e-5 with weight decay 0.0732, 9% warmup and linear decay. Training resumed during epoch 1. Patience 6 permitted all six epochs.

| Epoch | PR-AUC | F1 (tuned) | Precision | Recall | ROC-AUC | Brier | Tuned threshold | Train loss |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.1315 | 0.2214 | 0.1583 | 0.3677 | 0.8070 | 0.0329 | 0.27 | 1.8113* |
| 2 | 0.1490 | 0.2430 | 0.1903 | 0.3362 | 0.8049 | 0.0314 | 0.17 | 1.6719 |
| 3 | 0.1642 | 0.2439 | 0.1942 | 0.3276 | 0.8331 | 0.0444 | 0.48 | 1.5823 |
| 4 | 0.1768 | **0.2672** | 0.1981 | 0.4106 | 0.8302 | 0.0365 | 0.12 | 1.5042 |
| **5** | **0.1801** | 0.2604 | 0.1968 | 0.3848 | 0.8341 | 0.0364 | 0.09 | 1.4248 |
| 6 | 0.1732 | 0.2570 | 0.2238 | 0.3019 | 0.8352 | 0.0426 | 0.54 | 1.3278 |

The 124.6-million-parameter baseline used `microsoft/codebert-base`, up to eight chunks of 510 body tokens plus special tokens, 128-token overlap, CLS then mean pooling, dropout 0.48 and a single linear output. The weighted BCE positive weight was 10 on the undersampled training set.

The first loss covers only post-resume batches. Epoch 4 maximized tuned validation F1, but epoch 5 won on the chosen PR-AUC objective. The historical F1 rule used 0.09. Its score scale and decision policy belong to CodeBERT alone.

### Graph baselines

The [RTX 4050 profiles](backend/ml/training/rtx4050.json) cover text, graph and hybrid experiments. Support in the trainer does not imply a completed full run. [Trainer logic](backend/ml/training/trainer.py) separates optimizer updates from accumulated micro-batches, checks gradient finiteness and advances the schedule on successful updates. The released graph profiles use BF16 autocast, seed 42, zero loader workers, reverse edges, AdamW, 0.01 weight decay, 6% warmup and linear decay. They allow ten epochs with patience three, maximizing validation recall at 5% FPR with PR-AUC as the tie-breaker.

| Frozen profile | Loss | Peak LR | Batch × accumulation | Norm cap | Per-batch graph limits |
| --- | --- | ---: | ---: | ---: | --- |
| [GATv2](releases/v1.0/secondary.json) | Weighted BCE, positive weight 5.93789 | 3e-5 | 16 × 2 | 5 | 4,096 nodes, 16,384 edges |
| [Hybrid R-GCN V2](releases/v1.0/primary.json) | Focal γ=2, positive weight 33.99557 | 1e-5 | 4 × 8 | 10 | 4,096 nodes, 16,384 edges |

**Original validation cohort** with 14,876 functions and 445 positives. Recall columns use empirical FPR budgets per epoch. Time is the training timer in seconds. VRAM is peak allocated MiB. Sources are the [GATv2 log](reports/GATv2_validation_epochs.csv), local archived Hybrid v1 `training_history.json` and [selection metadata](reports/Hybrid_RGCN_vs_GATv2/metadata.json).

| Model | Epoch | Loss | Recall @1% | @5% | @10% | AP | ROC-AUC | Seconds | MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GATv2 | 1 | 0.4395 | 13.93% | 45.17% | 58.20% | 18.80% | 0.8533 | 1377 | 138.2 |
| GATv2 | **2** | 0.3889 | 13.03% | 45.17% | 60.67% | 19.51% | 0.8581 | 1327 | 132.4 |
| GATv2 | 3 | 0.3819 | 13.48% | 43.60% | 60.90% | 19.58% | 0.8585 | 1281 | 126.4 |
| GATv2 | 4 | 0.3783 | 12.58% | 44.49% | 61.57% | 19.59% | 0.8594 | 1328 | 138.5 |
| GATv2 | 5 | 0.3757 | 12.81% | 43.15% | 60.67% | 19.48% | 0.8589 | 1316 | 129.3 |
| Hybrid v1 | **1** | 1.1183 | 14.38% | 52.36% | 69.21% | 23.68% | 0.8912 | 15798 | 3068.8 |
| Hybrid v1 | 2 | 0.9113 | 17.98% | 50.79% | 70.34% | 25.48% | 0.8919 | 16232 | 2972.0 |
| Hybrid v1 | 3 | 0.8427 | 16.63% | 50.56% | 71.46% | 24.30% | 0.8882 | 16093 | 3071.1 |
| Hybrid v1 | 4 | 0.7868 | 18.43% | 51.91% | 69.44% | 25.32% | 0.8858 | 15834 | 3071.2 |

Training timers sum to 1.84 and 17.77 hours respectively. GATv2 selected epoch 2 and Hybrid v1 selected epoch 1. Their empirical 5% cutoffs were 0.4315841495990753 and 0.6477982401847839. At those cutoffs GATv2 recorded 201 TP, 714 FP, 13,717 TN and 244 FN (45.17% recall, 21.97% precision, 37.29% F2). Hybrid v1 recorded 233 TP, 709 FP, 13,722 TN and 212 FN.

### Calibration, ensembles and unsuccessful alternatives

- [Overlap analysis](reports/Hybrid_RGCN_vs_GATv2/overlap.csv) found 172 positives detected by both, 29 by GATv2 alone, 61 by Hybrid alone and 183 missed by both at the original 5% operating points. An oracle union covers 262/445 (58.88%). A real union also collects false positives.
- [Validation calibration](reports/validation_calibration/metrics.csv) measured pooled Brier / 15-bin ECE for Hybrid v1 at 0.0736 / 0.1509 raw, 0.0731 / 0.1221 with temperature scaling, 0.0267 / 0.0065 with Platt scaling and 0.0255 / 0.0050 with isotonic regression. The V2 policy applies no such calibrator.
- [Project-disjoint validation](reports/ensemble_validation/README.md) compared OR, AND, maximum score, weighted averaging and logistic stacking. At the 5% target only stacking met the pooled transfer budget (199 TP, 676 FP). Its fold FPR ranged from 0.04% to 15.98%. No method met 1% overall. [Nested evaluation](reports/nested_thresholds/README.md) found a wide paired recall interval for conservative Hybrid versus stacking (−17.24 to +7.69 points). The old conservative 0.7786493301391602 cutoff was never the V2 production rule.
- [Error analysis and pilots](reports/optimization42/README.md) compared weighting, focal loss, balanced sampling and hard negatives. Focal gained six detections with local thresholds but only one after transfer. Every arm exceeded 5% transferred FPR.
- [Size and pooling ablations](reports/size_bias_v2/README.md) examined attention, normalization, size-stratified sampling and matched hard negatives. Attention gained one large-function detection while large-group FPR rose from 82.7% to 87.3%. Paired project intervals included zero. The experiment retained mean pooling and natural sampling.
- [Loss sweeps](reports/size_bias_v2/LOSS_REPORT.md) selected γ=2 at the full negative-to-positive ratio. Weighted BCE → focal recall was 44.0% → 44.8% (seed 42), 29.6% → 32.0% (43) and 14.4% → 17.6% (44). The paired change was +2.13 points (95% CI −2.15 to +5.56), AP +0.29 points (−0.36 to +1.17). Unweighted validation BCE worsened from 0.513 to 0.641. The pilot cannot establish a reliable gain from loss alone.

## Production validation

The [V2 run](reports/hybrid_v2_results/README.md) used 158,005 training functions, length bucketing and checkpoint intervals of 500 updates. The validation split supplied both checkpoint selection and cutoff selection. AP denotes average precision, reported as PR-AUC. Recall at a budget includes tied scores together. F2 weights recall more heavily than precision.

| Epoch | Train focal | Validation BCE | Recall @1% | @5% | @10% | PR-AUC | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | .2565 | .4129 | 15.82% | 52.11% | 69.62% | 23.95% | 3:57:18 |
| **2** | **.2147** | **.4443** | **21.31%** | **54.64%** | **71.73%** | **26.53%** | **2:48:01** |
| 3 | .1925 | .4042 | 20.25% | 54.43% | 71.10% | 26.46% | 2:51:30 |
| 4 | .1660 | .2926 | 19.20% | 50.63% | 68.57% | 25.20% | 2:49:57 |
| 5 | .1353 | .2383 | 17.72% | 46.62% | 65.82% | 23.00% | 2:50:14 |

| Epoch | Median norm | p95 | Maximum | Clipped / 4,938 |
|---|---:|---:|---:|---:|
| 1 | 4.01 | 23.34 | 425.41 | 844 (17.1%) |
| 2 | 2.79 | 20.31 | 196.72 | 598 (12.1%) |
| 3 | 2.69 | 24.80 | 319.06 | 660 (13.4%) |
| 4 | 2.78 | 36.36 | 1,251.10 | 767 (15.5%) |
| 5 | 2.93 | 41.31 | 1,263.77 | 834 (16.9%) |

All **24,690** optimizer updates completed with finite recorded pre-clip norms, zero AMP skips, skipped batches or OOM retries. Epoch 3 missed the best recall by one detection. Lower validation BCE in later epochs coincided with worse recall. The run restored epoch 2 after three non-improving epochs. The increasing gradient tail warrants monitoring but does not establish causality.

Elapsed time was **15 h 50 m 54 s** from 20 December 2026 13:03:19 IST to 21 December 04:54:13. Training timers include approximately 50 minutes of standby. Peak PyTorch allocation was 3,058 MiB. One-minute device samples reached 3,985 MiB used and 77 °C.

### Matched and expanded comparisons

| Checkpoint / graphs | Cohort | TP / FP | Recall | FPR | Precision | F2 | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| v1 / v1 | Matched | 233 / 709 | 52.36% | 4.91% | 24.73% | 42.80% | 23.68% |
| v1 / v2 | Matched | 235 / 719 | 52.81% | 4.98% | 24.63% | 42.98% | 23.69% |
| v2 / v2 | Matched | 249 / 714 | 55.96% | 4.95% | 25.86% | 45.39% | 26.36% |
| v1 / v2 | Expanded | 246 / 752 | 51.90% | 4.98% | 24.65% | 42.50% | 23.71% |
| v2 / v2 | Expanded | 259 / 750 | 54.64% | 4.97% | 25.67% | 44.58% | 26.53% |

Matched rows compare the original 14,876 IDs. Expanded rows include 691 recovered functions. These comparisons fit separate validation cutoffs to each cohort. Applying old cutoffs unchanged to expanded graphs instead gave 5.11% FPR for GATv2 and 5.19% for Hybrid v1. See [migration results](reports/primevul_v2/README.md).

V2 gained 16 detections on matched functions relative to the original pipeline. At the deployed expanded cutoff it detected 240 matched and 19 recovered positives. The overall gain was 26, from 233 to 259. Adding the recovered detections to the separately optimized matched count would overstate performance.

| V2 validation budget | Cutoff | TP | FP | Recall | Full-source recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1% | 0.7606506943702698 | 101 | 150 | 21.31% | 14.09% |
| **5%** | **0.642432451248169** | **259** | **750** | **54.64%** | **36.12%** |
| 10% | 0.5888891220092773 | 340 | 1,492 | 71.73% | 47.42% |
| 20% | 0.5117166042327881 | 396 | 2,965 | 83.54% | 55.23% |

### Where the model struggles

| Nodes | Total | TP / positives | Recall | FP | FPR |
|---|---:|---:|---:|---:|---:|
| ≤32 | 5,682 | 10 / 19 | 52.63% | 10 | 0.18% |
| 33–128 | 6,498 | 26 / 99 | 26.26% | 41 | 0.64% |
| 129–256 | 1,729 | 15 / 74 | 20.27% | 63 | 3.81% |
| 257–512 | 898 | 28 / 95 | 29.47% | 130 | 16.19% |
| 513–1,024 | 380 | 65 / 72 | 90.28% | 244 | 79.22% |
| >1,024 | 380 | 115 / 115 | 100% | 262 | 98.87% |

Size is measured before pruning. Above 512 nodes the model flagged **506 of 573 negatives**. At or below 128 nodes it missed 82 of 118 positives. Project mix matters too. QEMU contributed 98 misses, while ImageMagick and ImageMagick6 contributed 531 of 750 false positives. Twelve validation projects had no positives, so recall there is undefined. See [project results](reports/hybrid_v2_results/projects.csv), [size groups](reports/hybrid_v2_results/sizes.csv) and [all operating points](reports/hybrid_v2_results/comparison.csv).

## Held-out results

The following comparison uses the **same frozen V2 policy** on different populations. Metrics other than full-source recall and coverage refer only to scored functions. FPR is FP divided by scored negatives. Full-source recall divides TP by every source positive, counting unscored positives as missed.

| Metric | Validation used for selection | Archived held-out PrimeVul evaluation |
| --- | ---: | ---: |
| Projects | 41 | 83 |
| Scored / source | 15,567 / 22,381 (69.55%) | 17,094 / 22,690 (75.34%) |
| Scored positives / source positives | 474 / 717 (66.11%) | 397 / 687 (57.79%) |
| TP / FP / TN / FN | 259 / 750 / 14,343 / 215 | 133 / 401 / 16,296 / 264 |
| Recall | 54.64% | 33.50% |
| Precision | 25.67% | 24.91% |
| FPR | 4.97% | 2.40% |
| F2 | 44.58% | 31.34% |
| PR-AUC | 26.53% | 21.58% |
| ROC-AUC | 89.94% | 89.51% |
| **Full-source recall** | **36.12%** | **19.36%** |

The local aggregate `artifacts/evaluation/frozen_primevul_epoch2/metrics.json` records a CUDA run of 1,767.13 seconds. Parse failures excluded 5,596 functions, including 290 positives. The held-out result represents **133 detections across 687 source positives**. The gap from validation cautions against treating a validation budget as a deployment guarantee.

The archived hashes match the local primary checkpoint, [production manifest](releases/v1.0/production.json) and [decision policy](releases/v1.0/hybrid_policy.json). The aggregate and per-function outputs are outside Git. This documentation review did not rerun evaluation or independently verify held-out membership or prediction rows.

| Verified identity | SHA-256 |
| --- | --- |
| Primary checkpoint | `080ec628089a2c636a23f824aeacae13de408c4d820ea4a7014c451a01015ba0` |
| Production manifest | `191752ed331d1e8ba55f68ebf4e28ab63dc8d70e0b566a8ceec6a4c228d8b852` |
| Policy file | `638001963a6ef65c6c2f73e8c1b8ebae8ec1437776d56b5d28521a03d5c84888` |

**Legacy split caveat.** The [text dataset audit](reports/DATASET_CARD.md) records 149 shared projects covering 21,287 test records and 14 residual validation/test overlaps. That experiment partly measures within-project generalization.

**Separate historical test.** The [CodeBERT evaluation](reports/FINAL_EVALUATION.md) used 25,911 functions (695 positive), yielding 17.39% precision, 35.40% recall, 23.32% F1, 16.32% PR-AUC, 0.2187 MCC and 0.8348 ROC-AUC. Rules alone gave 6.25% F1 and taint alone 0%. Different cohorts, coverage and objectives preclude a head-to-head test claim. No equivalent held-out GATv2 result was verified.

## Benchmarks and detection checks

The [real-world testing report](reports/REAL_WORLD_TESTING.md) records 74 authenticated loopback requests on Windows 11, Python 3.14.0, Core i5-13420H, 16,024 MiB physical RAM and RTX 4050 Laptop GPU with 6,141 MiB VRAM and driver 610.91. All 64 C/C++ requests used the expected device and frozen checkpoint. Ten Python requests were static only.

For a 16-function C snippet, the warm median fell from 2,375 ms on CPU to 947 ms on CUDA. For a single short function, the first CUDA request took 21.52–65.01 seconds across two fresh processes. Plan for cold starts separately from steady-state latency.

### Warm scans

End-to-end HTTP latency in milliseconds, median (minimum–maximum) over five requests per device and case. The ratio uses the unrounded CPU and CUDA medians. Arithmetic inputs measure cost, not detection. The Python row measures static analysis in each server environment.

| Input | Bytes | Lines | Scored / present | CPU ms | CUDA ms | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| C, one short function | 93 | 5 | 1/1 | 141 (125–155) | 69 (66–93) | 2.05× |
| C, four functions | 372 | 20 | 4/4 | 679 (624–786) | 239 (207–311) | 2.84× |
| C, sixteen functions | 1,494 | 80 | 16/16 | 2,375 (2,325–2,454) | 947 (920–1,051) | 2.51× |
| C, one long function | 3,057 | 123 | 1/1 | 5,033 (4,902–5,385) | 379 (344–456) | 13.27× |
| C, 52 functions | 4,878 | 260 | 50/52 | 7,435 (7,087–7,774) | 3,374 (2,818–3,906) | 2.20× |
| C++, four functions | 372 | 20 | 4/4 | 661 (625–753) | 236 (230–256) | 2.80× |
| Python, padded to upload limit | 1,000,000 | 3 | Static only | 839 (783–917) | 742 (705–843) | — |

### Cold scans and capacity

The first authenticated ML request after readiness scanned a 93-byte C function. Disk and OS caches remained intact. RAM combines server and child working sets. VRAM includes background applications. Arrows show ready baseline to sampled peak.

| Device and trial | Ready (s) | First scan (s) | Launch + scan (s) | Server RAM (MiB) | Device VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| CPU 1 | 1.77 | 18.15 | 19.92 | 63 → 1,905 | 634 → 816 |
| CPU 2 | 1.15 | 12.39 | 13.54 | 63 → 1,896 | 475 → 479 |
| CUDA 1 | 1.66 | 21.52 | 23.19 | 62 → 1,938 | 678 → 1,365 |
| CUDA 2 | 2.87 | 65.01 | 67.88 | 63 → 2,024 | 658 → 1,352 |

Across warm and cold trials the process tree peaked at **1,958 MiB CPU** and **2,024 MiB CUDA** RAM. Device-wide VRAM peaked at **1,608 MiB**. Sampling approximately every 50 ms can miss brief peaks or double-count shared memory. Do not infer safe worker density, remote latency or repository throughput from these single-client runs.

**Research storage.** At migration, the [V2 training and validation store](reports/primevul_v2/README.md) measured 25.970 GiB in total, including 2.473 GiB graphs, 23.448 GiB features and 0.050 GiB manifests (rounded independently). Allow additional space for raw data, previous versions, model snapshots, optimizer states and temporary files. Serving needs the primary assets and runtime cache, with separate capacity for SQLite history. The full research store is unnecessary for scanning.

### What the fixtures caught

| Evaluation | TP | FP | TN | FN | Recall |
|---|---:|---:|---:|---:|---:|
| Static, existing regression fixtures | 92 | 0 | 63 | 0 | 100% |
| Static, new paired examples | 0 | 0 | 21 | 21 | 0% |
| Static, combined | 92 | 0 | 84 | 21 | 81.4% |
| Hybrid R-GCN V2, scored C/C++ only | 0 | 0 | 14 | 18 | 0% |

The [197-case ledger](reports/multilingual_validation/CASES.md) distinguishes curated regressions from new paired cases. The expected CWE and line appeared on 92 of 113 vulnerable snippets. One Rust snippet had an additional unmatched CWE. All 21 new positives were missed, comprising one hardcoded credential argument per language and four examples each in C and C++ covering unchecked reads, unchecked writes, use after free and uncontrolled format strings. One vulnerable global declaration lacked a scorable function. All 32 scorable C/C++ snippets fell below threshold, including 18 vulnerable and 14 benign examples. With no model alerts, precision is undefined.

The [historical CrossVul evaluation](reports/CROSSVUL_EVALUATION.md) measured file-level rules plus taint on 9,923 before/after pairs across 11 languages, yielding 49.9% precision and 23.9% recall. It excludes Kotlin and Swift. A file-level alert need not identify the patched location. This evaluation, the controlled fixture set and the PrimeVul function-level metrics answer different questions.

## Storage and archival

The [storage audit](reports/STORAGE_AUDIT.md) measured **82,567,693,191 logical bytes** in 40,018 workspace files before cleanup. This is a research checkout, far larger than the inference payload. Only 127 disposable pytest, Ruff and bytecode files were removed (787,670 bytes). The follow-up inventory measured 82,566,923,697 bytes including the initial audit file, before later documentation edits.

**External archival is deferred.** The [archive plan](reports/STORAGE_AUDIT.md#external-archive-candidates-and-restore-order) identifies 17 directories totaling 78,285,444,930 bytes. They remain local. No independent backup or restore drill has been verified. Preserve datasets, training and release checkpoints, cached embeddings, graph shards, evidence and ignored migration helpers together. The candidate total is not confirmed reclaimable space.

## Testing and continuous integration

The resilience tests cover deep nesting (controlled 400), binary NUL input (reject or count as a ZIP skip), partial syntax warnings, worker replacement after timeout and rejection of explicit null account configuration. A partial parse can still produce a numeric security score.

These are **recorded local runs**. Counts overlap and should not be added.

| Evidence | Result and scope |
| --- | --- |
| [V2 graph migration](reports/primevul_v2/README.md) | 894 regression checks passed with CUDA. The CPU-only pass skipped 23 CUDA checks. |
| [Post-hardening audit](reports/SECURITY_AUDIT.md), 23 December 2026 | 1,609 passed, 1 skipped, 1,608 warnings in 136.01 s. The legacy CodeBERT checkpoint was missing. Review the warning breakdown before upgrading dependencies. |
| [Scanner checks](reports/REAL_WORLD_TESTING.md), 24 December 2026 | 240 targeted passes, 47 warnings in 89.22 s with offline Hybrid checks. Coverage included CPU, automatic CUDA, simulated fallback, routing, accounts, limits and recovery. |
| [Full deployment regression](reports/DEPLOYMENT_VERIFICATION.md), 26 December | 1,601 passed, 2 skipped, 1,608 warnings in 161.24 s. The browser module lacked Playwright and the legacy CodeBERT checkpoint was absent. |
| Browser follow-up | 15 passed in 14.55 s after matching Playwright and Chromium versions. The legacy integration remains unverified. |
| [Post-cleanup inference](reports/STORAGE_AUDIT.md), 26 December | 2 passed, 47 warnings in 56.34 s. Forced CPU and automatic CUDA both used the frozen model. |

For a development checkout, activate the environment, install a compatible PyTorch package first and use the following commands.

```sh
python -m pip install -r backend/requirements.txt ruff
python -m pip install -e .
python -m ruff check .
python -m pytest backend/tests -q
git diff --check
```

For the browser suite install Playwright, run `python -m playwright install chromium` and set `CODESENTINEL_E2E=1` before `python -m pytest backend/tests/e2e -q`. With trusted offline assets, set `CODESENTINEL_HYBRID_E2E=1`, `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` before `python -m pytest backend/tests/test_hybrid_production.py -q`. The legacy CodeBERT integration uses a separate switch and files.

For the broader discovery used in the security audit, set the browser and Hybrid switches above, then run from the repository root.

```sh
python -B -c "import pytest, reports.size_bias_v2, sys; sys.exit(pytest.main(sys.argv[1:]))" --import-mode=importlib -q
```

The [test workflow](.github/workflows/tests.yml) runs Ubuntu and Windows pytest jobs with CPU PyTorch, JavaScript syntax checks using Node 24, Ruff, browser checks, CLI packaging and a Docker smoke test. The [scan workflow](.github/workflows/codesentinel-scan.yml) scans `backend/app`, `frontend` and `scripts` with a HIGH gate and SARIF upload. Its explicit exclusions are `vulnerability_service.py`, `taint_service.py` and `language_rules.py` under the service directory. These checks do not establish CUDA performance or production model availability. The repository workflows do not automatically deploy a production service.

## Repository guide

| Path | Use |
| --- | --- |
| [backend/app](backend/app) | Runtime API, CLI, configuration, account handling, persistence and scanner |
| [frontend](frontend) | Browser assets and pages. Needed when serving the UI |
| [backend/ml](backend/ml) | Inference depends on the graph, embedding and model implementations. Offline training and evaluation utilities live alongside them. |
| [releases/v1.0](releases/v1.0) | Release metadata, frozen profiles and verification scripts. See [artifact requirements](#model-provisioning). |
| [backend/tests](backend/tests) | Unit, integration, regression, security and end-to-end tests |
| [scripts](scripts) | Benchmark, diagnostics, data checks and research entry points |
| [reports](reports) | Dataset audits, reproducible analysis scripts, metrics, historical reports and deployment evidence |
| [research](research/README.md) | Archived experiments and repository audit inventories |
| [docs](docs) | Design notes and existing UI captures. Older plans describe historical intent. |
| [.github/workflows](.github/workflows) | CI and security scan automation |
| `data/` and `artifacts/` | Local databases, source corpora, shards, caches, weights and run outputs. Keep private data and large artifacts outside Git. |

## Troubleshooting and FAQ

| Question | What to check |
| --- | --- |
| Why does `/` show JSON or `/ui/` return 404? | Start from the repository root with `SERVE_FRONTEND` pointing to the frontend directory. Restart after changing settings. |
| Why does Compose refuse to start? | Supply valid `ACCOUNT_KEY_HASHES` JSON. Null, duplicate digests and placeholders are invalid. Verify that the volume is writable by the service user. |
| Why is history empty after enabling accounts? | Legacy history is separate. Verify the API base, account ID and database volume. Avoid copying private records between accounts. |
| Why is a parser missing? | Check `codesentinel languages` and `/supported-languages`. Install the pinned grammar in the interpreter running the service. |
| Why is there no model score? | Check language eligibility, `--ml` or `ML_ENABLED`, cache access, manifest identity, complete functions, parse status and the function budget. Inspect `unscored`. |
| What if CUDA is unavailable? | Use `ML_DEVICE=cpu` with compatible dependencies, then check device metadata. Allow for slower warm requests. A fingerprint mismatch requires the correct assets. |
| Why did an upload or scan fail? | Check byte and entry limits, UTF-8, binary content, malformed syntax and depth. Reduce the workload for repeated timeouts. Avoid blind retries on overload. |
| Can a score of 100 certify safe code? | No. Check partial parses, skips, suppressions, truncation, rule coverage and ML failures. Review sensitive code manually. |
| Can I train on the test set or pick a cutoff from these results? | Keep held-out data out of fitting and selection. Use independent project groups for calibration, selection and future evaluation. |

## Roadmap

These are proposed priorities. None is a release guarantee.

1. Improve static coverage of the documented credential and memory-related misses with benign counterexamples and line-level regression expectations.
2. Reduce graph exclusions while preserving original spans. Report recovery rates by class, project and language.
3. Investigate graph-size shortcuts and project-level false-positive drift on new development cohorts. Preserve the frozen v1.0 policy for comparison.
4. Validate language-specific ML on independent projects before expanding beyond C/C++. Resolve sparse positive coverage first.
5. Verify containerized inference, account-volume recovery and a separate external backup restore before moving historical assets.
6. Qualify a patched Transformers version against preprocessing fingerprints, then repeat CPU, CUDA and resource-isolation checks.

## References and contributions

Read the [experiment protocol](reports/EXPERIMENT_PROTOCOL.md), [PrimeVul provenance and references](reports/DATASET_CARD.md), [CrossVul provenance](reports/CROSSVUL_V2.md), [multilingual routing verification](reports/LANGUAGE_ROUTING_VERIFICATION.md), [release notes](releases/v1.0/README.md) and [release manifest](releases/v1.0/manifest.json). For deployment, use the current production manifest and policy over historical training instructions.

To contribute, branch from a current checkout and keep changes focused. Include the failing case, a benign control, expected and observed behavior, and relevant test commands. For a language change, cover detection, parser selection, graph semantics, CWE and location, capability routing and unsupported inputs. For model research, record split hashes, configuration, seed, hardware, exclusions and both scored and full-source metrics. Use a separate experiment directory and preserve release assets. Exclude secrets, private source, databases, checkpoints and generated caches from pull requests. Report sensitive security issues privately to the maintainer.

## License

CodeSentinel AI is distributed under the [MIT License](LICENSE), copyright 2026 MANISH REDDY. Dataset licenses, source-project copyrights, pretrained model terms and third-party dependency licenses apply independently. Verify redistribution rights before sharing any research bundle.
