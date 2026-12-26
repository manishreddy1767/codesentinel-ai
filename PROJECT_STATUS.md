# CodeSentinel AI project status

Updated 26 December 2026. See the [V1.0 changelog](CHANGELOG.md) for the release history and the [user guide](README.md) for setup, commands and API usage.

| Area | Verified state | Remaining work |
| --- | --- | --- |
| [Analysis](README.md#language-support) | Static analysis for 13 languages. Frozen Hybrid scores for C and C++ only. | Validate other languages independently before enabling ML. |
| [Detection](reports/REAL_WORLD_TESTING.md) | Synthetic ML recall 0/18. Static findings covered 92/113 vulnerable snippets. | Address missed patterns and evaluate project and graph-size bias. |
| [Security](reports/SECURITY_AUDIT.md) | Named accounts, owner-scoped history and terminable workers. | Qualify a compatible fix for the open Transformers advisory. Keep standalone serving disabled. |
| [Deployment](reports/DEPLOYMENT_VERIFICATION.md) | Native CPU/CUDA verified. Default Docker static smoke passed in CI. | Test containerized inference, volume recovery and GPU passthrough. |
| [Storage](reports/STORAGE_AUDIT.md) | Frozen assets preserved. Only disposable caches removed. | External archival deferred pending verified off-volume backup and restore. |

The [model release](releases/v1.0/README.md) is frozen. The [experiment protocol](reports/EXPERIMENT_PROTOCOL.md), [historical text evaluation](reports/FINAL_EVALUATION.md) and [V2 training report](reports/hybrid_v2_results/README.md) describe separate research stages. Interpret their metrics with their own cohorts and selection criteria.
