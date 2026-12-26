# CodeSentinel AI V1.0 release readiness

26 December 2026 · Native Windows release candidate · Base commit `e60c04f36796aa2bd134e0491450bbf84209999a` plus local release documentation

## Decision

**GO for native deployment as a human-reviewed scanner.** The application passed the native release checks on CPU and CUDA. No release-blocking application defect was reproduced. The decision covers static analysis for 13 languages and optional Hybrid R-GCN V2 function review for C and C++ with trusted, separately provisioned artifacts.

**Do not use a clean scan as a security clearance.** The model missed every scored positive in the synthetic fixture evaluation. This decision does not approve unattended vulnerability adjudication, public internet exposure, containerized ML or the legacy CodeBERT path.

## Regression evidence

The full repository run reported **1,616 passed, 1 skipped, 0 failures and 1,608 warnings in 217.93 seconds**. The temporary JUnit record confirmed the following subsets, already counted in that total.

| Test module | Passed | Evidence |
| --- | ---: | --- |
| [Browser](../backend/tests/e2e/test_browser.py) | 15 | Playwright and matching Chromium headless shell, real UI and local API |
| [Account security](../backend/tests/test_account_security.py) | 9 | Named account configuration, ownership and rotation |
| [Security](../backend/tests/test_security.py) | 18 | Request and application controls |
| [Scan runtime](../backend/tests/test_scan_runtime.py) | 3 | Timeout, worker replacement, overload and failure recovery |
| [Scan resilience](../backend/tests/test_scan_resilience.py) | 7 | Input handling and recovery |
| [Production Hybrid](../backend/tests/test_hybrid_production.py) | 8 | Real CPU and automatic CUDA, policy integrity, graph failures and simulated fallback |

Only `test_ml_service.py::test_real_checkpoint_scores_code` was skipped. The opt-in legacy integration requires `data/checkpoints/best_codebert.pt`, absent locally. Both production device cases executed. Warning counts are recorded without a new warning-by-warning review. The [security audit](SECURITY_AUDIT.md) covers the earlier warning analysis.

The run used Python 3.14.0, PyTorch 2.14.1+cu130 and an RTX 4050 Laptop GPU. CUDA availability was checked in the pytest process. Playwright and its browser were provided through temporary paths. Both E2E switches (`CODESENTINEL_E2E` and `CODESENTINEL_HYBRID_E2E`) and both offline switches (`HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE`) were set to 1. The command below shows the discovery and reporting options, omitting the temporary JUnit path and device printout.

```sh
python -B -c "import pytest, reports.size_bias_v2, sys; sys.exit(pytest.main(sys.argv[1:]))" --import-mode=importlib -p no:cacheprovider -q --tb=line -rs
```

Ruff 0.17.7 passed `ruff check . --output-format github`. Node syntax checks passed for all 13 frontend JavaScript files. `pip check` found no broken requirements. All 19 application, nine ML and two development direct pins matched the installed versions. Dependency consistency does not resolve the open advisory below.

## Independent application smoke

Two fresh Uvicorn processes ran from the backend directory on loopback with debug off, random named-account keys, temporary SQLite storage and offline assets. Both returned healthy storage, all 13 parsers, UI HTTP 200 and anonymous history HTTP 401. The same synthetic C function produced static findings and an available epoch-2 prediction on each requested device.

| Forced device | First request | Sigmoid score | Policy decision |
| --- | ---: | ---: | --- |
| CPU | 17.58 s | 0.302175 | Below threshold |
| CUDA | 19.79 s | 0.302391 | Below threshold |

These are single observations during the audit, not comparative benchmarks. After process replacement the owner retrieved the stored CPU result. The owner could export JSON. A second authenticated account had empty statistics and received 404 for foreign retrieval, export and deletion in both sessions. No credentials or source payloads appear in this report.

## Release identity and handling

The [release verifier](../releases/v1.0/verify.py) passed before and after testing. SHA-256 checks covered both original and release weights, both configurations and both vocabularies against the [freeze manifest](../releases/v1.0/manifest.json). The [production manifest](../releases/v1.0/production.json) matched the runtime digest pin, primary architecture, vocabulary, checkpoint identity and [policy](../releases/v1.0/hybrid_policy.json). The inclusive validation threshold remains **0.642432451248169**. No release metadata or weights changed.

| Role | Epoch | Checkpoint SHA-256 |
| --- | ---: | --- |
| Hybrid R-GCN V2 primary | 2 | `080ec628089a2c636a23f824aeacae13de408c4d820ea4a7014c451a01015ba0` |
| GATv2 secondary | 2 | `9b6df9e587e53c10d821db28cf9effdfdabaeb51a471bad31a2a4e76263053ea` |

The application, frontend, release manifests and screenshot paths are tracked. The [production handoff](STORAGE_AUDIT.md#minimum-production-handoff) identifies weights, vocabulary and offline cache assets that Git does not supply. Transfer those separately through a trusted channel. Retain the complete release bundle for verification. Keep account databases outside public directories. The [deployment report](DEPLOYMENT_VERIFICATION.md) records missing-artifact behavior and CPU fallback.

## Publication and secret checks

- The release documentation set includes this decision, [README](../README.md), [changelog](../CHANGELOG.md), [status](../PROJECT_STATUS.md), [model release notes](../releases/v1.0/README.md), [security audit](SECURITY_AUDIT.md), [scanner results](REAL_WORLD_TESTING.md), [inference contract](HYBRID_PRODUCTION.md), [deployment verification](DEPLOYMENT_VERIFICATION.md) and [storage audit](STORAGE_AUDIT.md). Include the complete working-tree documentation changes when publishing. This audit did not create a commit or publish a release.
- Local paths and heading anchors were checked using rendered Markdown and case-sensitive Git paths. Two historical research references outside the release set cannot resolve from a public checkout. The experiment log in `backend/ml/FINAL_ML_REPORT.md` is absent and the checkpoint linked in `reports/hybrid_v2_results/README.md` is deliberately ignored. Do not publish private artifacts to satisfy those references.
- Eleven of twelve distinct external links returned HTTP 200 directly. The [PyPI JSON documentation](https://docs.pypi.org/api/json/) rate-limited the direct check and was verified separately through a web reader.
- Git ignore checks covered local dotenv files, account databases and release weights. No tracked credential file, database or weight file was identified. Pattern checks for private key headers, common token formats, credential-bearing URLs and literal credentials flagged only synthetic fixtures in four test files covering history, storage, repository redaction and language rules. This is a working-tree check, not a guarantee about Git history, binary contents or external secret stores.

## Remaining limitations

1. **Detection.** [Synthetic testing](REAL_WORLD_TESTING.md) measured 0/18 ML recall and 92/113 static recall. [Held-out PrimeVul](../README.md#held-out-results) had 33.50% recall among scored positives and 19.36% across all source positives. Review unscored functions and static evidence manually. No new model evaluation or tuning was performed.
2. **Security.** Transformers 5.24.1 retains [GHSA-p9cj-vqc4-6qf6](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6). Keep standalone serving disabled. The scanner uses local offline inference. A compatible patched version still needs fingerprint and inference verification. Use named accounts on shared systems and secure transport for network access.
3. **Deployment.** The prior [static Docker CI job](https://github.com/manishreddy1767/codesentinel-ai/actions/runs/51505172860/job/159173185124) passed. Docker ML, GPU passthrough, mount permissions and persistence across container recreation remain unverified. No Docker ML readiness claim is made.
4. **Recovery.** External archival and restore verification are deferred. No historical datasets, checkpoints or caches were deleted. The tests used isolated temporary state and did not exercise disaster recovery or sustained production load.
