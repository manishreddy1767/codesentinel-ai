# CodeSentinel AI real-world testing report

24 December 2026 · Windows laptop · Frozen Hybrid R-GCN V2, epoch 2

**CUDA reduced warm scan latency, but cold startup varied substantially.** For a 16-function C snippet, median end-to-end latency was 2.38 s on CPU and 0.95 s on CUDA. For the smallest C input, the first request took 12–18 s on CPU and 22–65 s on CUDA. Readiness alone did not imply the model was resident.

**Detection remains the larger limitation.** The static analyzer missed all 21 new vulnerable paired examples. **Synthetic ML recall was 0% (0/18)**. All 14 scored benign fixtures were also below threshold, so precision was undefined. One additional vulnerable C/C++ snippet was unscored. A clean scan is not evidence that code is safe. This report separates new, controlled measurements from previously published real-code evidence.

For production readiness, see [deployment verification](DEPLOYMENT_VERIFICATION.md). The [archived PrimeVul evaluation](../README.md#held-out-results) uses a different population. These fixtures do not estimate prevalence or field recall.

## Latency and memory

All **74 authenticated requests** completed and were stored in temporary databases. All 64 C/C++ requests used the requested device and the same verified checkpoint and threshold. The 10 Python requests used only static analysis. No eligible request reported a graph extraction failure or reported token truncation. The 52-function input reached the configured 50-function limit on every run. No timing fixture triggered a static or model alert.

### Warm requests

Median and observed minimum–maximum in milliseconds, five scans per device per row. The ratio is CPU median divided by CUDA median. Higher ratios indicate shorter CUDA times.

| Input | Bytes | Lines | Scored / present | CPU ms | CUDA ms | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| C, one short function | 93 | 5 | 1/1 | 141 (125–155) | 69 (66–93) | 2.05× |
| C, four functions | 372 | 20 | 4/4 | 679 (624–786) | 239 (207–311) | 2.84× |
| C, sixteen functions | 1,494 | 80 | 16/16 | 2,375 (2,325–2,454) | 947 (920–1,051) | 2.51× |
| C, one long function | 3,057 | 123 | 1/1 | 5,033 (4,902–5,385) | 379 (344–456) | 13.27× |
| C, 52 functions | 4,878 | 260 | 50/52 | 7,435 (7,087–7,774) | 3,374 (2,818–3,906) | 2.20× |
| C++, four functions | 372 | 20 | 4/4 | 661 (625–753) | 236 (230–256) | 2.80× |
| Python, padded to upload limit | 1,000,000 | 3 | Static only | 839 (783–917) | 742 (705–843) | — |

Function count and body length both matter. The 3,057-byte function took longer on CPU than sixteen shorter functions combined, but completed faster on CUDA. The 13.27× ratio is specific to that sample. The Python row compares two already-warm server processes. It measures no GPU acceleration.

### Cold starts

Time to readiness is measured from server launch to the first successful health response. The first scan is the same 93-byte C function in every trial. Launch plus scan is the sum of the two intervals. RAM and VRAM show the ready baseline followed by the highest sampled usage during that first request.

| Device and trial | Ready (s) | First scan (s) | Launch + scan (s) | Server RAM (MiB) | Device VRAM (MiB) |
|---|---:|---:|---:|---:|---:|
| CPU 1 | 1.77 | 18.15 | 19.92 | 63 → 1,905 | 634 → 816 |
| CPU 2 | 1.15 | 12.39 | 13.54 | 63 → 1,896 | 475 → 479 |
| CUDA 1 | 1.66 | 21.52 | 23.19 | 62 → 1,938 | 678 → 1,365 |
| CUDA 2 | 2.87 | 65.01 | 67.88 | 63 → 2,024 | 658 → 1,352 |

The second CUDA cold scan succeeded on GPU without fallback. The run does not isolate the cause of the longer startup. Two observations per device are insufficient for a reliable tail-latency estimate.

### Warm memory peaks

Highest sampled usage in MiB across the five requests per row. Each column is maximized independently.

| Input | CPU-run RAM | CUDA-run RAM | CPU-run device VRAM | CUDA-run device VRAM |
|---|---:|---:|---:|---:|
| C, one short function | 1,899 | 1,933 | 639 | 1,364 |
| C, four functions | 1,899 | 1,933 | 639 | 1,377 |
| C, sixteen functions | 1,822 | 1,937 | 677 | 1,364 |
| C, one long function | 1,885 | 1,896 | 941 | 1,518 |
| C, 52 functions | 1,836 | 1,947 | 654 | 1,608 |
| C++, four functions | 1,871 | 1,875 | 807 | 1,515 |
| Python, static only | 1,958 | 1,982 | 743 | 1,515 |

Across all measured scans, sampled peak RAM was **1,958 MiB on CPU** and **2,024 MiB on CUDA**. The highest device-wide GPU usage was **1,608 MiB of 6,141 MiB**, about 930 MiB above that trial's ready baseline. This difference includes background fluctuations. The model can remain in memory during later static-only requests. These are single-client measurements and do not establish a safe simultaneous-worker count.

## Measurement method

- Local Windows 11, Python 3.14.0, Intel Core i5-13420H, 16,024 MiB physical RAM, RTX 4050 Laptop GPU with 6,141 MiB VRAM, driver 610.91. CPU and CUDA used the same frozen Hybrid R-GCN V2 epoch 2, threshold 0.642432451248169, checkpoint SHA-256 `080ec628089a2c636a23f824aeacae13de408c4d820ea4a7014c451a01015ba0`. The model and tokenizer were available locally. No model parameters, thresholds, precision options or scanner limits were changed.
- [Benchmark harness](scan_benchmark/measure.py) launched fresh loopback Uvicorn processes, each with a random account token and temporary SQLite database. It checked that the model was not loaded at readiness. A cold request was the first ML scan after readiness. The process was cold but caches on disk and in the OS were not cleared. Trial order was CPU, CUDA, CUDA, CPU. Only the first trial per device included warm measurements.
- Timed authenticated HTTP POST requests to `/analyze` from client dispatch through JSON response decoding. This includes transport, server parsing, worker handoff, static analysis, eligible graph and text preprocessing, inference and database writes. Input generation, client JSON encoding, UI rendering and external network latency are excluded. Warm measurements include end-to-end overhead and do not isolate GPU kernel time.
- Each warm row covers five sequential requests on one warmed service. The C and C++ samples use repeated arithmetic functions, with a separate 120-operation function to vary length independently of function count. The 1 MB Python boundary sample is a small function followed by comment padding. It exercises input size without the syntax density of a real million-byte file. Sizes are UTF-8 source bytes, not wire bytes.
- RAM is the sum of the server and child process working sets. Shared pages can be counted more than once. VRAM is device-wide usage via NVML, including Windows, the desktop and other apps. CPU-mode VRAM reflects background use, not a CPU model allocation. The sampler recorded before and after values and polled at approximately 50 ms plus collection overhead. Short peaks can be missed, especially for the smallest warm requests. Sampling and other laptop activity can affect timings.
- [Raw measurements](scan_benchmark/measurements.jsonl) include readiness, source hashes, observed device, score, coverage and timing. Memory arrays are ordered as RAM then total device VRAM in MiB. To repeat, archive the existing JSONL and run `.venv\Scripts\python.exe -B reports\scan_benchmark\measure.py` from the repository root with the offline release, Windows NVML and psutil installed.

## Detection evidence

The latency fixtures contain simple arithmetic, not a detection benchmark. The table below uses the [separate labeled fixture set](multilingual_validation/README.md). [All 197 expected and actual outcomes](multilingual_validation/CASES.md) include CWE IDs and lines where applicable.

| Evaluation | TP | FP | TN | FN | Recall |
|---|---:|---:|---:|---:|---:|
| Static, existing regression fixtures | 92 | 0 | 63 | 0 | 100% |
| Static, new paired examples | 0 | 0 | 21 | 21 | 0% |
| Static, combined | 92 | 0 | 84 | 21 | 81.4% |
| Hybrid R-GCN V2, scored C/C++ only | 0 | 0 | 14 | 18 | 0% |

The current replay matched all 197 prior finding lists (type, severity, CWE and line) and ML outcomes. The maximum absolute change across the 32 CUDA scores was zero.

Static analysis returned the expected CWE and line for 92/92 detected positives and 92/113 vulnerable snippets overall. The 21 misses comprised one hardcoded credential argument in each language and four patterns in both C and C++ (unchecked array read, unchecked write, use after free and uncontrolled format string). One Rust snippet had an additional unmatched CWE. Zero false-positive snippets on these benign examples does not imply a zero production false-positive rate.

Of 33 eligible C/C++ snippets, 32 had a usable graph. One vulnerable global declaration lacked a function and remained unscored. All scores were below 0.642432451248169. Precision is undefined because the classifier flagged nothing. The other 164 cases were static-only. Model predictions apply to functions and do not localize a line or assign a CWE.

### Historical real-code context

No external datasets or held-out splits were scanned for this run. These older results have different labels, units and class balances. They should not be pooled with fixture results.

- The [CrossVul evaluation](CROSSVUL_EVALUATION.md) measured combined rules and taint on 9,923 before/after pairs in 11 languages. File-level precision was 49.9% and recall 23.9%. Kotlin and Swift were absent. An alarm anywhere in a file may be unrelated to the patched vulnerability.
- The [frozen Hybrid production report](HYBRID_PRODUCTION.md) records 259 TP, 750 FP, 14,343 TN and 215 FN on 15,567 historical validation functions, with 54.64% recall, 25.67% precision and 4.97% FPR. Full-source recall was 36.12%. These validation predictions informed policy selection and are not an independent test estimate.

## Confirmed defects and fixes

These application fixes preceded the timing run. No scanner, model or policy change was made for this benchmark.

| Reproduced behavior | Fix and regression evidence |
|---|---|
| Deep nesting could produce HTTP 500 | The analyzer converts graph recursion exhaustion to a controlled 400. A following scan succeeds. |
| NUL-containing input could be treated as clean text | Direct source is rejected. ZIP entries are skipped and counted as binary. |
| Syntax errors could receive a perfect score without a warning | Best-effort results now carry a partial-parse warning through the stored response, UI and Markdown report. A score remains possible and cannot establish safety. |
| A timed-out thread could continue working | Spawned workers are terminated and reaped on deadline. Tests verify PID replacement, 504 responses, no partial history, capacity rejection and recovery. |
| Explicit null account configuration could enable legacy mode | Startup validation rejects null in the environment and dotenv files. Named-account tests cover ownership, rotation and foreign reads and deletes. See the [security audit](SECURITY_AUDIT.md). |

## Verification and remaining limits

**240 targeted tests passed** in 89.22 seconds with 47 warnings. The run enabled the real frozen Hybrid integration checks with offline assets. It covered the production CPU and automatic CUDA paths, fallback simulation, scanner resilience, timeouts, language routing and fixtures, account boundaries, request security and repository analysis. The test modules were `test_hybrid_production`, `test_scan_resilience`, `test_scan_runtime`, `test_language_corpus`, `test_language_routing`, `test_account_security`, `test_security` and `test_api_repository`. The warning summary was suppressed for this run. The [previous full-suite audit](SECURITY_AUDIT.md) separately records the earlier warning review. Benchmark script lint and Git whitespace checks passed.

The benchmark is a small controlled sample. It does not measure concurrent throughput, cold downloads, full repository scan latency, browser rendering, or deployment over a network. The test suite checks overload, recovery and mixed-language ZIP behavior separately. No inference settings were tuned. No production training, weight updates or decision-policy changes were performed.
