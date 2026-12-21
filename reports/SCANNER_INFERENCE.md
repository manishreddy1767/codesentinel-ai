# C/C++ scanner inference verification

21 December 2026 · Frozen Hybrid R-GCN V2 epoch 2

**Hybrid scoring was active on both devices.** The [benchmark](../scripts/benchmark_scanner.py) called the FastAPI scanner in a fresh process per device with the legacy text loader blocked. Each request checked availability, actual device, epoch, checkpoint SHA-256, validation threshold, function name, score bounds and persistence. A static fallback, missing function or unexpected CPU fallback would fail the run. The source fixtures were parsed, never executed.

[Raw measurements](scanner_inference.json) · [Production manifest](../releases/v1.0/production.json) · [Decision policy](../releases/v1.0/hybrid_policy.json) · [Preprocessing verification](HYBRID_PRODUCTION.md)

## Measurements

| Device | Cold C request | Warm C median / max | Warm C++ median / max | Peak process working set | Peak PyTorch allocated / reserved |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4050 Laptop GPU | 9.50 s | 64.55 / 70.09 ms | 64.19 / 76.75 ms | 1,965.2 MiB | 749.6 / 766.0 MiB |
| CPU | 8.47 s | 101.61 / 108.42 ms | 85.01 / 92.72 ms | 1,839.2 MiB | N/A |

The first C request included lazy imports, verification and model loading. After one warm-up per language, ten sequential requests per fixture measured end-to-end in-process HTTP handling, static analysis, graph construction, inference and temporary SQLite storage. Timings exclude Python process startup, network transport and browser rendering. Peak working set includes the entire process. CUDA allocator counters exclude driver overhead and unrelated processes. These small synthetic functions do not establish throughput or maximum memory for large files or concurrent scans.

| Fixture | CUDA score | CPU score | Static findings |
| --- | ---: | ---: | --- |
| C copy function | 0.095349 | 0.095139 | One finding at line 3 |
| C++ integer doubling function | 0.100879 | 0.100495 | None |

All ten warm scores repeated exactly per fixture and device. Both examples were below the validation threshold of 0.642432451248169. The C finding remained visible. These scores show the inference path is active. They provide no accuracy estimate.

## Interpretation and failure behavior

- The API, CLI, web interface and Markdown reports distinguish localized static findings from whole-function review scores. A range identifies a function. It does not localize a vulnerability. SARIF retains only static alerts in results and stores function reviews separately in the run properties.
- Signed margin is the score minus the threshold. It is not a calibrated confidence estimate. Device precision can affect borderline decisions. Project and size bias, truncation and missing graph coverage limit generalization.
- Unscored functions retain their ranges and extraction or alignment reason. Request limits and repository timeout skips are tracked separately. A missing model leaves static analysis available. The standalone CodeBERT implementation remains selectable explicitly. Its weights and policy are unnecessary for Hybrid.
- The Hybrid model still requires the verified GraphCodeBERT cache, graph vocabulary and primary checkpoint. The remaining 11 languages stay static-only.

## Verification

The targeted suite passed 1,140 tests in 30.38 seconds. One opt-in standalone CodeBERT test was skipped. There were 47 dependency warnings. Real Hybrid CPU and CUDA tests exercised the API, saved history, CLI and mixed ZIP processing. Controlled fixtures checked threshold equality, missing graphs, truncated input, frontend rendering in Node, SARIF separation and Markdown output. Ruff, JavaScript syntax, release hash verification and git diff --check passed.

Run from the repository root in PowerShell with the development environment, psutil and local release assets available.

```powershell
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='3'
$env:CODESENTINEL_HYBRID_E2E='1'
.venv\Scripts\python.exe -B scripts/benchmark_scanner.py --device cuda
.venv\Scripts\python.exe -B scripts/benchmark_scanner.py --device cpu
.venv\Scripts\python.exe -B -m pytest -q backend/tests/test_hybrid_production.py backend/tests/test_ml_frontend_report.py
```

No training, held-out dataset access or checkpoint changes were needed.
