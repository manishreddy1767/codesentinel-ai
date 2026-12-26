# Deployment verification

26 December 2026 · CodeSentinel AI v1.0 · commit `e60c04f36796aa2bd134e0491450bbf84209999a`

**Scope.** Windows native Uvicorn, isolated SQLite history, named accounts and the frozen Hybrid R-GCN V2 epoch 2 release. The default Docker image has separate CI evidence. Containerized ML and persistent Docker volumes remain unverified. This exercise used synthetic source, no training, no downloads of model assets and no live customer credentials.

## Live deployment checks

The probes launched fresh loopback Uvicorn processes from the backend directory on ephemeral ports. Each scenario generated two independent random keys in memory, configured the server with SHA-256 digests and sent raw keys only in request headers. Debug mode was off. History used a temporary directory. No keys, digests of credentials, account databases or request bodies are included in this report.

| Check | Observed result |
| --- | --- |
| Startup | Health and UI returned 200. Anonymous history requests returned 401. |
| Missing checkpoint | Pointing the worker at a nonexistent checkpoint left the real release untouched. Health identified the missing file. A C scan returned 200 in 0.57 s, stored static findings and explicitly reported ML unavailable with no score. |
| Restart and storage | The first server process was terminated. A new process using the same temporary database and account mapping retrieved the owner's stored result with its original unavailable-ML status. |
| Isolation | The owner could fetch the record. The other valid key received 404 for read, report export and delete, both before restart and on the newly scored record after restart. |
| CPU selection | After restart, the real checkpoint was restored through configuration. With CUDA hidden from the process and device selection set to auto, the same C fixture returned 200 in 9.29 s. ML was active on CPU with score 0.302175 and static findings retained. |
| Timeout and worker recovery | One scan slot and a deliberately short three-second deadline produced 504 after 3.06 s during cold C analysis. Account statistics showed zero saved scans. The next Python request returned 200 and was stored. |

The times are individual local observations, not service-level targets. The restart check covers committed records after process replacement. It does not cover a host power failure or interruption during a write.

## Regression evidence

| Check | Result |
| --- | --- |
| Full repository pytest discovery | 1,601 passed, 2 skipped, 0 failed, 1,608 warnings in 161.24 s. Both frozen Hybrid tests (CPU and auto) and both worker timeout cases passed. |
| Browser follow-up | 15 passed in 14.55 s with Playwright and matching Chromium headless shell in temporary storage. |
| Dependency and static checks | pip check found no broken requirements. Ruff, Node syntax checks for 13 JavaScript files, release verification and Git whitespace checks passed. |

The full run skipped the browser module because Playwright was absent. The installed browser revision 1255 initially differed from the temporary Playwright requirement 1260. Installing the matching headless shell resolved all 15 browser setup errors. The browser pass is separate from the full run. The remaining skip is the opt-in legacy CodeBERT integration, whose separate checkpoint is absent. No legacy model was substituted. Warning counts are reported without a fresh per-warning review.

The [worker tests](../backend/tests/test_scan_runtime.py) exercise snippet and repository timeouts, overload rejection (503), removal of the old worker PID, replacement and recovery after an exception. [Account tests](../backend/tests/test_account_security.py) exercise account configuration, ownership and rotation. [Hybrid tests](../backend/tests/test_hybrid_production.py) distinguish real frozen inference from simulated CUDA out-of-memory recovery. The latter substitutes a failing forward call to verify CPU retry. No physical GPU memory exhaustion was induced.

### Reproduction

Use a disposable environment with the [development dependencies](../backend/requirements.txt), compatible PyTorch, Playwright with its matching Chromium browser and offline assets. Do not inherit production keys. Set `CODESENTINEL_E2E=1`, `CODESENTINEL_HYBRID_E2E=1`, `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. From the checkout root, the full run used importlib discovery with the research namespace loaded and a temporary JUnit output file.

```sh
python -B -c "import pytest, reports.size_bias_v2, sys; sys.exit(pytest.main(sys.argv[1:]))" --import-mode=importlib -q --tb=line -rs
python -B releases/v1.0/verify.py
python -m pip check
ruff check . --output-format github
git diff --check
```

The [storage inventory](STORAGE_AUDIT.md#minimum-production-handoff) records the exact primary payload of 1,001,398,232 bytes and post-cleanup CPU and CUDA checks. The [fixture benchmark](REAL_WORLD_TESTING.md) recorded 0% synthetic ML recall despite successful inference. A successful deployment check establishes that scoring operates, without establishing detection accuracy.

## Production requirements

- **Runtime.** Python 3.14, [application pins](../backend/requirements-app.txt), [ML pins](../backend/requirements-ml.txt) and a matching PyTorch wheel. The local GPU environment uses PyTorch 2.14.1+cu130 and an RTX 4050 Laptop with 6 GiB VRAM. CPU mode here uses that same installation. A CPU-only wheel needs separate image verification.
- **Release.** Provide `best_codebert.pt` (501,188,410 bytes) and sibling `node_types.json` (3,703 bytes) in `artifacts/releases/v1.0/primary/`. Keep the [manifest](../releases/v1.0/production.json) and [policy](../releases/v1.0/hybrid_policy.json) trusted and read-only. Provide the complete offline GraphCodeBERT encoder and tokenizer cache, including snapshot references and blobs. Allow roughly 1 GB for the primary payload and one encoder snapshot, plus dependencies, cache variants, history and backups. Neither training data nor the secondary model is needed for serving the primary.
- **Identity.** The release verifier matched primary SHA-256 `080ec628089a2c636a23f824aeacae13de408c4d820ea4a7014c451a01015ba0` and secondary `9b6df9e587e53c10d821db28cf9effdfdabaeb51a471bad31a2a4e76263053ea`. Preserve the inclusive validation cutoff `0.642432451248169`.
- **Access.** Use `ACCOUNT_KEY_HASHES` with unique high-entropy token digests and stable account IDs. Configure `DEBUG=false`, restricted `CORS_ALLOW_ORIGINS`, HTTPS and per-client limits. The live probes used `RATE_LIMIT_PER_MINUTE=30`. Protect reports, backups and stored source excerpts. Do not print environment dumps or resolved Compose secrets.
- **Paths.** Set `SERVE_FRONTEND` to the frontend directory and `DATABASE_PATH` to writable persistent storage. Persist the entire parent directory, including the sibling account database directory. In Docker use `/srv/data` writable by UID 10001. Mount the primary directory at `/srv/artifacts/releases/v1.0/primary` and the cache under a readable `HF_HOME`, both read-only.
- **Inference.** Use `ML_ENABLED=true`, `ML_BACKEND=hybrid`, `ML_DEVICE=auto` or `cpu` and offline loading. The default limits are two concurrent scans per API process, 180 seconds for individual analysis and 290 seconds for repositories. Budget memory for each active process. Verify a real score and model device after startup.

## Container evidence and remaining risks

[GitHub Actions job 159173185124](https://github.com/manishreddy1767/codesentinel-ai/actions/runs/51505172860/job/159173185124) passed on the audited commit on 24 December. It built and started the default image, checked HTTP health, parsers, UI, unauthorized access, authenticated PHP scanning, storage and non-root execution. This is previously recorded CI evidence. Docker and Podman were unavailable locally.

- **Untested here** — Compose startup, container health-state transitions, mounted model and cache permissions, persistence across container recreation, CPU image inference and NVIDIA container passthrough. The [default build](../Dockerfile) omits PyTorch. `WITH_ML=1` installs CPU PyTorch. A GPU container requires a CUDA build and compatible runtime.
- **Readiness** — the Docker probe checks HTTP reachability. Inspect the [health response](../backend/app/api/health.py) for storage and parser status. Optional ML availability is separate. A 200 response alone cannot confirm model readiness.
- **Operational limits** — no external network, reverse proxy, TLS termination, extended load, database restore or real hardware-failure exercise. Test these before public rollout. Review the [security audit](SECURITY_AUDIT.md) for the remaining Transformers serving advisory. Keep the standalone serving interface disabled.
