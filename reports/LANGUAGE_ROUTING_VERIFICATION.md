# Language-aware inference verification

21 December 2026 · CodeSentinel AI v1.0

## Deployment decision

The scanner checks the registered language before loading a model. A model's own declaration cannot expand the C/C++ allowlist. Static analysis runs independently and its risk score remains unchanged by optional inference.

| Language | Static graph analysis | Scanner ML policy |
| --- | --- | --- |
| C, C++ | AST, CFG, DFG and CPG with function-level reaching definitions | Optional text scoring when the checkpoint covers that specific language |
| Python, Java, JavaScript, TypeScript | Same graph families with function-level reaching definitions | Static only |
| Go, Rust, C#, PHP, Ruby, Kotlin, Swift | Same graph families with source-order definition linking | Static only |
| Unregistered language | Explicit snippet request rejected with HTTP 422. Unrecognized automatic detection returns HTTP 400. | No scoring |

The [registry](../backend/app/language_registry.py) defines eligibility. The [scorer](../backend/app/services/ml_service.py) checks language declarations, dataset metadata, the validation-selected policy, the probability threshold and the checkpoint SHA-256 against the policy. The legacy PrimeVul identity path remains supported. Treat checkpoint and policy files as trusted local artifacts. Digest matching verifies pairing, not independent evidence of prediction quality.

The language catalog, snippet and upload responses, repository file entries and CLI JSON expose capabilities. Check parser availability separately in the catalog. An eligible language may still lack a usable model. Inspect ml_prediction.available and reason, or the repository summary. The CLI requests scores only with --ml. The browser and Markdown report distinguish static-only analysis from a missing model.

## End-to-end evidence

The [routing fixtures](../backend/tests/test_language_routing.py) used an isolated SQLite store. All 13 registered languages passed automatic snippet detection, graph node and edge checks, history retrieval, file-extension routing and a vulnerable upload with expected CWE and line. Each non-C/C++ fixture completed without invoking the model loader. The text scoring path used a controlled test double.

Regression coverage included aliases, unknown languages, Java main detection, filename precedence, malformed policy thresholds, mixed-language declarations, missing artifacts, ZIP order and scoring budgets, CLI results, static-only browser rendering and Markdown exports. The graph tests checked source spans, typed relationships and serialization. The static corpus included benign and vulnerable examples.

**Final suite:** 1,115 passed, 1 skipped, 1 warning in 24.82 seconds across 39 test modules. Ruff, Node syntax validation, release fingerprint verification and git diff --check passed. Git reported a Windows line-ending notice.

## Frozen model compatibility

Both release checkpoints, configurations and vocabularies matched the [release manifest](../releases/v1.0/manifest.json). Strict CPU loading and inference on two synthetic functions produced four finite single logits.

| Frozen checkpoint | C | C++ | SHA-256 |
| --- | --- | --- | --- |
| Hybrid R-GCN V2 epoch 2 | Pass | Pass | 080ec628089a2c636a23f824aeacae13de408c4d820ea4a7014c451a01015ba0 |
| GATv2 epoch 2 | Pass | Pass | 9b6df9e587e53c10d821db28cf9effdfdabaeb51a471bad31a2a4e76263053ea |

The smoke check used a C addition function and a C++ doubling function, coarsened CPGs, the frozen local GraphCodeBERT encoder, per-release vocabularies, 773 features and reverse edges. Hybrid also received aligned text and DFG inputs. This verifies input compatibility only. No accuracy or threshold estimates were made.

**Runtime limitation.** The graph models require graph inputs and run separately from the scanner's text scorer. The default data/checkpoints/best_codebert.pt and decision_policy.json were absent. The optional real CodeBERT API scoring test was skipped. This installation therefore falls back to static findings for C/C++ under the default settings. No multilingual model was substituted.

Source detection is heuristic. Supply an explicit language for ambiguous snippets. Static rules and taint analysis may miss dynamic behavior or report false positives. Broader ML routing requires independent per-language validation with leakage-controlled cohorts.

No training, checkpoint changes, dataset evaluation or held-out test access occurred.

## Reproduce the targeted suite

From the repository root with the development environment active, run the following PowerShell command.

```powershell
$env:HF_HUB_OFFLINE='1'; $env:PYTHONDONTWRITEBYTECODE='1'; python -B -m pytest -q -rs --disable-warnings --tb=short -p no:cacheprovider `
  backend/tests/test_language_routing.py `
  backend/tests/test_multilingual_registry.py `
  backend/tests/test_language_graph_semantics.py `
  backend/tests/test_repository_ml.py `
  backend/tests/test_cpg_extraction.py `
  backend/tests/test_cpg_service.py `
  backend/tests/test_cpg_coarsening.py `
  backend/tests/test_cpg_recovery_flow.py `
  backend/tests/test_graph_schema.py `
  backend/tests/test_graph_shards.py `
  backend/tests/test_graph_relations.py `
  backend/tests/test_graph_features.py `
  backend/tests/test_graph_pruning.py `
  backend/tests/test_graph_pyg.py `
  backend/tests/test_graph_vocabulary.py `
  backend/tests/test_dfg_languages.py `
  backend/tests/test_cfg_languages.py `
  backend/tests/test_dfg_reaching.py `
  backend/tests/test_taint_languages.py `
  backend/tests/test_taint_service.py `
  backend/tests/test_vulnerability_service.py `
  backend/tests/test_ml_service.py `
  backend/tests/test_api.py `
  backend/tests/test_api_repository.py `
  backend/tests/test_api_frontend_integration.py `
  backend/tests/test_crossvul_eval.py `
  backend/tests/test_cli.py `
  backend/tests/test_language_corpus.py `
  backend/tests/test_frontend_languages.py `
  backend/tests/test_cfg_service.py `
  backend/tests/test_dfg_service.py `
  backend/tests/test_graphcodebert_alignment.py `
  backend/tests/test_hybrid_dataset.py `
  backend/tests/test_pyg_dataset.py `
  backend/tests/test_embedding_cache.py `
  backend/tests/test_api_history.py `
  backend/tests/test_ml_frontend_report.py `
  backend/tests/test_report.py `
  backend/tests/test_serve_frontend.py
```
