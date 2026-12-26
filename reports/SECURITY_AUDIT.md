# CodeSentinel AI security audit

23 December 2026 · Local Windows checkout · Python 3.14 · Node 26.13.1

## Decision

Use named accounts for every network, proxy or container deployment. Direct loopback without account configuration remains a single-user mode. One high-severity upstream advisory remains in the ML environment. Its documented serving entry points are absent from CodeSentinel. This review does not certify an internet-facing deployment.

## Complete post-hardening regression run

**23 December 2026 · 1,609 passed, 1 skipped, 0 failures, 1,608 warnings in 136.01 seconds.** This was the full security rerun. See the [26 December deployment regression](DEPLOYMENT_VERIFICATION.md) for the subsequent full suite and separate browser run. The initial run passed 1,607 tests. A separate configuration probe exposed the null-setting regression described below. The complete rerun included two new tests and the fix.

The final run used repository-root pytest discovery with `--import-mode=importlib`, the research namespace loaded, Chromium E2E and Hybrid E2E enabled, and offline model loading. No test paths were excluded. Warning summaries were enabled and JUnit records were checked. Only `test_ml_service.py::test_real_checkpoint_scores_code` was skipped. The separate legacy CodeBERT file `data/checkpoints/best_codebert.pt` was absent. No production training was launched.

| Final run subset | Passed | Verified scope |
|---|---:|---|
| Account security and API security | 27 | Named-account configuration, rejected credentials, legacy separation, concurrent history and stats, ownership for reads, downloads and deletion, token rotation, limits and origin handling |
| Scan runtime | 3 | Forced termination, PID retirement, rejection at capacity, replacement after both deadline types, exception handling and slot release |
| Frozen Hybrid production | 8 | Real CPU and automatic CUDA scoring on RTX 4050 Laptop GPU with PyTorch 2.14.1+cu130, pinned epoch and threshold, API and CLI output, simulated CUDA failure with CPU retry |
| Multilingual routing | 20 | Language-specific routing, unsupported models and history |
| Chromium | 15 | Browser interactions in an isolated server with ML disabled |

Subset counts are included in the full total. Targeted Ruff, Python dependency consistency, installed project requirement bounds and Git whitespace checks passed. This local run did not verify live production credentials, proxy behavior, Docker or remote CI.

### Warning review

| Count | Warning | Assessment |
|---:|---|---|
| 1,601 | PyG inspector calls Python's private typing API without `type_params` | Compatibility risk for Python 3.15. Recheck before upgrading Python. |
| 4 | Transformers deprecates `gradient_checkpointing_enable` | Future v6 migration issue in gradient tests. Separate from the open serving advisory. |
| 2 | Optional `torch-scatter` accelerator absent | CUDA max-pooling performance notice. Both affected tests passed. |
| 1 | PyTorch warns about TorchScript on Python 3.14+ | Compatibility risk. The frozen inference checks passed on the tested stack. |

No emitted warning identified an authentication, isolation, worker cleanup or checkpoint integrity failure. The warning review does not clear the retained Transformers advisory or replace a dependency rescan. No warnings were suppressed to obtain this result.

## Dependency findings

Severity in this table is the upstream GHSA rating from OSV. It does not measure exploitability in this application. Duplicate PYSEC and GHSA records were counted once.

| Component | Upstream severity | Evidence and disposition |
|---|---|---|
| filelock 4.2.4 | 5 moderate, 25 low | [Release advisories](https://pypi.org/pypi/filelock/4.2.4/json) include lock integrity and local filesystem issues. Updated to 4.3.0. No active records returned for the patched version. |
| setuptools 78.1.0 | 1 high, 1 moderate, 1 low | [PackageIndex path traversal](https://github.com/advisories/GHSA-5rjg-fvgr-3xxf), [source distribution exclusion bypass](https://github.com/advisories/GHSA-h35f-9h28-mq5c) and [legacy Windows wheel installation](https://github.com/advisories/GHSA-xmj3-9gf7-h52w). Updated to 84.1.0, the first release covering all three. Raised the isolated build minimum in pyproject.toml. |
| transformers 5.24.1 | High, open | [GHSA-p9cj-vqc4-6qf6 / CVE-2026-145808](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6) concerns model selection in `transformers serve`. CodeSentinel uses a local frozen predictor. Do not enable the separate serving command or expose its endpoints. |

The 5.25.0 trial passed dependency resolution but failed both CPU and automatic-device frozen inference checks with an encoder fingerprint mismatch. The check covers model configuration and weights. This does not establish which input changed. Restored 5.24.1 and removed the two trial-only dependencies, kernels and tomlkit. Do not bypass the fingerprint check. Revalidate any replacement against frozen preprocessing, model outputs and policy before updating the release.

### Coverage and reproducibility

- Queried the [PyPI release JSON API](https://docs.pypi.org/api/json/) for 94 virtual environment distributions and two additional browser test packages (Playwright and greenlet). All 96 lookups succeeded on both inventories. Compared non-withdrawn advisories, checking the public torch version without its local CUDA suffix. Initial count was 34 unique GHSAs. The final inventory returned one. Only filelock and setuptools changed versions. Both are pinned in `backend/requirements-ml.txt`.
- Checked severity via [OSV](https://osv.dev/). Package metadata is a snapshot. It cannot rule out unreported defects, platform-specific CUDA issues, vulnerabilities in bundled native libraries or different future dependency resolutions. The app requirements are not a complete transitive lock.
- The 13 JavaScript files under `frontend/assets/js` use local modules. No tracked npm package manifest or lockfile was found. There was no npm dependency tree to audit. Node syntax checks passed. FastAPI's separate documentation pages use jsDelivr major aliases. At audit time these resolved to [swagger-ui-dist 5.36.0](https://data.jsdelivr.com/v1/package/resolve/npm/swagger-ui-dist@5) and [redoc 2.5.4](https://data.jsdelivr.com/v1/package/resolve/npm/redoc@2). OSV npm version queries returned no direct advisories. The CDN aliases can change and bundled subdependencies were not independently verified. Restrict documentation access on hosted deployments.
- `pip check` passed. PyTorch stayed at 2.14.1+cu130 with CUDA 13.0 available on the RTX 4050 Laptop GPU. Existing server processes should be restarted before relying on the updated packages. No production training or changes to frozen weights, manifests or thresholds.

## Application controls and residual risks

These severity estimates reflect deployment impact and are separate from package advisory ratings.

| Risk | Safeguard and evidence | Remaining exposure |
|---|---|---|
| High, account isolation | `backend/app/api/security.py` authenticates a distinct random token against operator-provisioned SHA-256 digests. The request context selects a dedicated SQLite file in `storage_service.py` for writes, reads, stats, exports and deletion. | Tokens are bearer credentials. They do not expire automatically. Use TLS, rotate tokens, protect backups and do not share browser profiles. A proxy can make public requests appear local. Always configure named accounts before enabling a proxy. |
| Medium, availability | `scan_runtime.py` uses bounded spawned processes. Timeout and cancellation kill and reap the affected process before returning capacity. Database writes run in the API process only after a completed scan. | Per-server-process limits do not impose absolute memory or GPU quotas. Concurrent workers can hold separate model copies. ZIP directory metadata is parsed before entry counting. Use OS resource isolation and upstream upload deadlines. |
| Medium, data handling | Browser tests cover text rendering, key use and tab-scoped storage. Static asset restrictions block representative checkpoint and policy files. Production loading verifies the configured release and uses restricted stream deserialization. | Same-origin scripts can read session storage. Stored analyses may contain sensitive source. Restrict database and artifact permissions. Offline training checkpoint loading is outside the production trust boundary. |

## Release hardening follow-up

### Identity and ownership

Set `ACCOUNT_KEY_HASHES` as documented in the README. This mode takes precedence over `API_KEY`. An explicitly empty map, malformed IDs, malformed digests and duplicate digests fail validation. Use high-entropy generated tokens, never passwords. The existing Settings API-key field sends the credential. Changing it clears the last cached result. The account ID is derived on the server. A foreign ID returns the same 404 as an absent ID. Legacy rows remain in the original database and are never automatically claimed. Rotating the digest under a stable ID preserves history. Never recycle account IDs. Restart after changing credentials and protect all files under `<DATABASE_PATH>.accounts/`.

Compose requires account configuration and publishes only on loopback by default. Direct unauthenticated and legacy single-key operation is restricted to loopback peers. Do not enable it on shared hosts or behind a proxy. Health and static assets remain public. There is no password login, cookie session or role hierarchy. All account tokens authorize the same operations within their own history.

### Worker boundary

The default is two workers per API process. Analysis starts after upload parsing. The 180-second snippet/file and 290-second repository budgets include worker startup and scoring. The browser allows 190 and 300 seconds respectively. A timed-out request receives HTTP 504. Saturation returns HTTP 503. A process can be reused after successful completion. Responses cross the worker boundary as JSON. A process boundary is not an OS sandbox. Workers share server OS privileges. Limit process count according to available VRAM. For a single constrained GPU consider `MAX_CONCURRENT_SCANS=1`.

### Transformers reachability

The [upstream advisory](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6) describes the separate Transformers serving command. Reviewed the FastAPI route table, CLI, Docker entry point, browser client and frozen predictor. Only snippet, file and ZIP analysis are registered as POST operations. Tests require HTTP 404 for both affected paths, `/load_model` and `/v1/audio/transcriptions`. Snippet validation rejects extra fields, including client model names, checkpoints and remote-code flags. File and ZIP routes pass source and language to the scanner, without binding form data to model configuration. The Hybrid loader selects its model from a pinned manifest, validates the policy, checkpoint and vocabulary, and checks the tokenizer and encoder before scoring.

The advisory is not reachable through these reviewed application paths. The installed package is still affected. Running `transformers serve` separately, adding a generic model-serving proxy or changing deployment entry points requires a new review. Keep the serving command disabled and retain the fingerprint checks. No claim is made about other upstream vulnerabilities.

### Post-hardening configuration regression

**High for deployments relying on account mode behind a local proxy. Fixed.** An explicit `ACCOUNT_KEY_HASHES=null` in either the environment or a dotenv file was decoded as an absent value. This allowed legacy mode to start. A request arriving from a loopback proxy could then reach single-user history under the legacy access rules. This configuration error did not grant access to the separate named-account databases.

The settings field now uses [Pydantic Settings NoDecode](https://raw.githubusercontent.com/pydantic/pydantic-settings/v2.7.0/pydantic_settings/__init__.py) and parses the supplied JSON before type validation. An explicit null fails validation. Only an omitted setting selects the default empty mapping. The package minimum is now 2.7 to include that API. The installed version and application pin remain 2.16.3. No dependency was upgraded.

Both sources were reproduced before the fix and covered by regression tests afterward. With a temporary database and an environment-provisioned account, the configured token returned 200 for history while the legacy and incorrect keys returned 401. Empty, malformed, null and duplicate-digest configurations were rejected. All 27 focused authentication and account tests passed. Restart the service after updating code or credentials.

### Earlier targeted regression results

Local Windows run on 23 December 2026. No production training was performed.

| Final checks on the hardened code | Observed result |
|---|---|
| Account, worker, API security, archive, history, repository ML, error handling, language routing, ML service and Hybrid production tests | 152 passed, 1 skipped, 47 warnings in 479.05 s. The legacy standalone CodeBERT test was skipped because its separate checkpoint is absent. |
| Chromium E2E, static serving, API/frontend integration, language UI and report tests | 61 passed in 217.66 s. Browser tests use an isolated database with ML disabled. |
| Frozen epoch-2 model | Both real CPU and automatic CUDA tests passed with offline loading enabled. The tests checked model identity, device, decision threshold, scoring, retrieval, ZIP analysis and CLI output. |
| Source checks | Targeted Ruff, JavaScript syntax for api.js and git diff whitespace checks passed. |

The two test groups total 213 passes. Tests using process-local predictor or parser doubles inject a local runner. Separate tests exercise the real process boundary. In particular, `test_scan_runtime.py` starts a non-cooperative sleep, verifies a concurrent request gets 503, verifies timeout returns 504, checks that the original PID has exited and runs a fresh job. Both regular and repository deadlines were tested. The original 55-second setting failed the cold-start trials. Separate successful cold snippet probes measured 73.5 s on CPU and 67.9 s on CUDA before choosing the new default. Timing depends on machine load.

`test_account_security.py` exercised two named users, legacy isolation, malformed credential configurations, rotation, duplicate credentials, concurrent counts, foreign reads, both export formats and deletion across snippet, file and ZIP submissions. It also checked the registered POST routes and rejection of model selection fields. Static review included the optional CLI ML path. The web application's existing landing page and styles were unchanged. There is no separate password login route in this checkout.

Docker was unavailable locally. The [default image smoke job](https://github.com/manishreddy1767/codesentinel-ai/actions/runs/51505172860/job/159173185124) subsequently passed on 24 December. Compose, containerized ML, GPU passthrough, volume recovery, live reverse proxies and sustained load remain unverified. Provision named accounts before enabling network access.

## Earlier dependency audit test evidence

The counts below predate the account and process changes. They are not a full-suite result for this revision.

The first focused run against Transformers 5.25.0 had 51 passes and two frozen-model failures. After rollback, default root pytest collection stopped on the relative imports in `reports/size_bias_v2/test_controls.py`. The complete run used pytest's importlib mode and preloaded that namespace package. No tests were removed or deselected. The project virtual environment was used with the temporary Playwright package directory on PYTHONPATH and a local Chromium executable configured via CODESENTINEL_CHROMIUM_PATH.

```powershell
$env:CODESENTINEL_E2E = "1"
$env:CODESENTINEL_HYBRID_E2E = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
.venv\Scripts\python.exe -B -c "import pytest, reports.size_bias_v2, sys; sys.exit(pytest.main(sys.argv[1:]))" --import-mode=importlib -q --tb=short -rs --disable-warnings
```

**Earlier full run** — 1,599 passed, 1 skipped, 0 failures, 1,608 warnings in 185.31 seconds. The warning list was suppressed and has not been individually reviewed. The skipped test was `backend/tests/test_ml_service.py::test_real_checkpoint_scores_code`. It needs the separate legacy CodeBERT checkpoint at `data/checkpoints/best_codebert.pt`, absent locally. The production Hybrid tests ran.

| Final JUnit subset | Passed | Evidence |
|---|---:|---|
| test_security | 18 | Key checks, rejected origins, streamed body limits and throttling |
| test_api_repository | 19 | Upload handling, traversal and symlink rejection, invalid archives, synthetic non-execution check and resource limits |
| test_scan_runtime | 2 | Timeout retains capacity until worker exit, failure releases capacity and masks internal details |
| test_serve_frontend | 6 | UI access, blocked fixture artifacts and script restrictions |
| test_hybrid_production | 8 | Pinned release checks, real epoch-2 CPU and automatic CUDA scoring, simulated CUDA failure with CPU retry |
| e2e/test_browser | 15 | Local Chromium, including tab key handling, text rendering, uploads, history and report interactions. Browser fixtures disable ML. |

The five focused modules passed all 53 cases in the full run. Subset counts are included in the total. Targeted Ruff checks, JavaScript syntax and `git diff --check` passed. No remote CI, cross-platform validation, adversarial load test or independent penetration test was performed.
