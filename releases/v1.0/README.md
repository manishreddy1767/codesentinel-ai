# CodeSentinel AI v1.0 model freeze

Frozen 21 December 2026. The [manifest](manifest.json) assigns roles and pins the checkpoint, model configuration and graph vocabulary for each model. Use the release copies for inference. The original artifacts, training histories and resume states remain in place. GATv2 is not an automatic replacement for the primary. CPU fallback uses the same Hybrid checkpoint.

| Role | Model | Best epoch | Validation recall at 5% FPR | Validation PR-AUC |
|---|---|---:|---:|---:|
| [Primary](primary.json) | Hybrid R-GCN V2 | 2 | 54.64% | 26.53% |
| [Secondary](secondary.json) | GATv2 | 2 | 45.17% | 19.51% |

Each result uses the model's own validation cohort. The Hybrid uses the expanded v2 graphs. GATv2 uses the original graph pipeline. These figures are not a matched comparison. Both runs used seed 42 and validation recall at 5% FPR with PR-AUC breaking ties. The JSON snapshots include checkpoint architecture, saved thresholds, selection metadata and historical training profiles. Historical output paths are provenance only.

## Verification

Run `.venv\Scripts\python.exe -B releases/v1.0/verify.py` from the repository root. It checks SHA-256 without loading any samples or running a model. The read-only local copies under `artifacts/releases/v1.0/{primary,secondary}` are Git-ignored. Preserve that directory alongside the tracked release metadata when transferring the release. The original and release copies share the same disk.

The manifest activates a guard for the project training launchers, resume commands and Trainer runs targeting this workspace. Inference and isolated external test fixtures remain available. This is an application guard. It cannot prevent unrelated scripts or an administrator from changing files. Training integration tests that attempt workspace runs will encounter the freeze. Do not reuse these directories for future experiments.

## Known limitations

- The saved Hybrid threshold 0.63 optimizes F2 and produced 5.84% validation FPR. The empirical 5% budget used 0.642432451248169 and achieved 4.97% FPR. GATv2 also stores an F2 threshold. Neither saved threshold guarantees a deployment FPR.
- Hybrid detected 259 of 474 scored validation positives. Counting 243 excluded positives as misses gives 259 of 717, or 36.12% full-source recall. An unavailable graph is an unscored case.
- Size and project bias persist. At the pooled budget, Hybrid flagged 262 of 265 negatives above 1,024 original nodes. QEMU recall was 32.88% and ImageMagick6 FPR reached 28.54%.
- The models depend on compatible graph extraction, node vocabulary, 34 directed relations and 773 input features. Hybrid additionally depends on the GraphCodeBERT tokenizer and chunk configuration. The release copies do not bundle all dependencies.
- Model selection and threshold estimates used validation data. The [training report](../../reports/hybrid_v2_results/README.md) used no test data. A later [archived evaluation](../../README.md#held-out-results) reported 33.50% scored recall and 19.36% full-source recall on held-out PrimeVul. The separate [synthetic fixture run](../../reports/REAL_WORLD_TESTING.md) measured 0% ML recall (0/18).

See the [production inventory](../../reports/STORAGE_AUDIT.md#minimum-production-handoff) for required assets and [deployment checks](../../reports/DEPLOYMENT_VERIFICATION.md) for CPU/CUDA evidence. Containerized ML remains unverified.
