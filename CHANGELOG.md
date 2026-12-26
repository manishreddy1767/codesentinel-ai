# Changelog

## V1.0.0

Release documentation updated 26 December 2026. The original application release was recorded on 30 November. The model freeze followed on 21 December. This entry describes the verified V1.0 configuration and its limitations.

### Scanner and interfaces

- Added static analysis for 13 languages with Tree-sitter parsing, syntax, control-flow and data-flow graphs, rule and taint findings, sanitizer checks and line-level suppression.
- Added browser and API workflows for snippets, files and ZIP repositories, account history, Markdown and JSON reports. The CLI also supports directories, SARIF, severity gates, GitHub Actions and pre-commit.
- Added explicit binary skips, partial-parse warnings and controlled handling of deep nesting. See [scanner testing](reports/REAL_WORLD_TESTING.md).

### Models and research

- Froze [Hybrid R-GCN V2 epoch 2](releases/v1.0/README.md) as the primary C/C++ classifier. GATv2 is secondary. The original CodeBERT experiment remains a [historical baseline](reports/FINAL_EVALUATION.md). Other languages use static analysis.
- Added hierarchical GraphCodeBERT, typed graph features, GATv2, R-GCN and hybrid fusion. The [validation policy](releases/v1.0/hybrid_policy.json) flags sigmoid scores at or above 0.642432451248169. Function scores remain separate from localized static findings.
- Documented [PrimeVul graph recovery](reports/primevul_v2/README.md) and [CrossVul v2 isolation](reports/CROSSVUL_V2.md). The multilingual vocabulary is separate from the production vocabulary.

### Security and deployment

- Added named accounts with separate SQLite histories and ownership checks. Legacy single-user access is limited to direct loopback. Stored results and exports can contain source excerpts.
- Bounded scan concurrency and added worker termination on timeout. Verified restart persistence, cross-account denial, recovery after a forced timeout, missing-checkpoint behavior and native CPU/CUDA inference. See [deployment verification](reports/DEPLOYMENT_VERIFICATION.md).
- Verified the default Docker build and static scan in CI. **Docker ML remains unverified**, including mounted artifacts, CPU inference, GPU passthrough and persistent volume recovery.
- **Open advisory.** Transformers 5.24.1 retains [GHSA-p9cj-vqc4-6qf6](https://github.com/advisories/GHSA-p9cj-vqc4-6qf6). Keep the standalone serving interface disabled. The attempted 5.25.0 upgrade failed frozen fingerprint checks. See the [security audit](reports/SECURITY_AUDIT.md).

### Evidence and limitations

- **Synthetic ML recall was 0%** on 18 vulnerable scored fixtures. All 14 benign scored fixtures were also below threshold. Static checks detected 92 of 113 positives, missing all 21 new paired positives. See [individual cases](reports/multilingual_validation/CASES.md).
- Validation full-source recall was 259/717 (36.12%). The [archived held-out evaluation](README.md#held-out-results) measured 133/687 (19.36%). The model scored 17,094 of 22,690 held-out functions. Missing graphs count as misses for source recall.
- The [end-to-end benchmark](reports/REAL_WORLD_TESTING.md) measured 2,375 ms CPU and 947 ms CUDA warm median latency for 16 C functions. Cold starts varied considerably.
- The 26 December full regression run recorded 1,601 passes, two skips and 1,608 warnings. All 15 browser checks passed separately after environment repair. The legacy CodeBERT integration still lacks its checkpoint.
- The [storage audit](reports/STORAGE_AUDIT.md) inventories the 1,001,398,232-byte primary model payload and its dependencies. Removed 127 disposable cache files. **External archival is deferred** until an independent backup and restoration drill succeed. No historical datasets or model checkpoints were removed.
