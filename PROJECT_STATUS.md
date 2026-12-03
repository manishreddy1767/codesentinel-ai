# CodeSentinel-AI — Project Status

**Last updated:** 2 Dec 2026

> ## 29 NOV 2026 — COMPLETE: APPLICATION, TRAINED MODEL AND FINAL EVALUATION
>
> **Application: complete and tested.** Persistence (SQLite), all planned
> endpoints plus stats/report/delete, repository (ZIP) analysis, every
> frontend page wired to real data, CFG/DFG and detectors for **13
> languages** (TypeScript, Go, Rust, C#, PHP, Ruby, Kotlin and Swift added
> 30 Nov). **899 passing**, plus 11 opt-in (1 real-checkpoint, 10 browser).
>
> **Phase 3 (2 Dec, complete):** multi-language CodeBERT for PHP, JavaScript,
> Python, Java, Ruby and Go. The six-epoch Run 2 selected epoch 3 by validation
> PR-AUC 0.1479, froze threshold 0.1200 and Platt calibration, then scored the
> test split once: F1 0.2335, PR-AUC 0.1643.
>
> **Follow-up evaluation prepared (2 Dec):** a new project-disjoint split for
> the six languages passed strict leakage audit. Its test split is unscored and
> reserved for length-bias, ablation and seed experiments.
>
> **Length-bias experiment prepared (2 Dec):** a train-only length-stratified
> 10:1 sampling candidate is available. The project-disjoint baseline is
> complete and the candidate was trained on 3 Dec. It increased short-function
> validation recall but lost about 20.4% overall PR-AUC, so it misses the
> acceptance target; no held-out test evaluation has been done.
>
> **Project-disjoint baseline complete (2 Dec):** seed 42 completed six epochs
> without crashes. Validation selected epoch 3 (PR-AUC 0.1480); the held-out
> test remains unscored.
> At threshold 0.05, validation recall was 0.9% below 360 characters versus
> 13.2% at/above 360.
>
> **Length-stratified candidate complete (3 Dec):** selected epoch 3 scored
> validation PR-AUC 0.1179; short/long recall was 13.9% / 14.7% at threshold
> 0.05. The baseline was 0.1480 PR-AUC with 0.9% / 13.2% recall.
>
> **Seed-43 baseline repeat paused (3 Dec):** safely stopped after the epoch 2,
> batch 11,250 checkpoint. All 26 resume-checkpoint checks passed; resume it
> later from `baseline_seed43/latest_checkpoint.pt`.
>
> **Tooling (30 Nov):** `codesentinel` CLI (text/JSON/SARIF/Markdown,
> `--fail-on`), GitHub Action with Code Scanning upload, pre-commit hook,
> Docker image, CI on Ubuntu and Windows (all jobs green), optional API key
> and rate limit, debug off by default.
>
> **Model: trained and served.** Data rebuilt from `data/raw` (reproduced the
> original counts exactly), CodeBERT trained 6 epochs with 0 crashes, best
> validation PR-AUC **0.1801** (epoch 5). The frozen checkpoint and policy are
> loaded by the API, which returns per-function scores for C/C++ in
> `/analyze` and `/analyze/file`, the results page and the report.
>
> **Test split: scored exactly once** (ledger: 1 entry), with a threshold and
> Platt calibration frozen on validation: **F1 0.2332, PR-AUC 0.1632** (6.09x
> chance), precision 0.1739, recall 0.3540 — against rules F1 0.0625 and the
> published CodeBERT F1 0.2086 on PrimeVul. Main limitation found: a strong
> **length bias** (recall 0 on functions under 360 characters). Full results:
> `reports/FINAL_EVALUATION.md`.

---

## 1. Environment (inspected 19 Sep 2026)

| Item | Value |
|---|---|
| OS / shell | Windows 11 Home Single Language · MINGW64 (Git Bash) + PowerShell |
| CPU | AMD Ryzen 7 5800H — 8 cores / 16 threads |
| RAM | 15.3 GB |
| Disk free (C:) | 250.6 GB |
| GPU | NVIDIA RTX 3050 Laptop — **4.0 GiB VRAM**, capability 8.6, bf16 supported |
| Python | 3.14.3 (`.venv`) — 29 Nov: torch 2.14.0+cu130 reinstalled, used for the final training and evaluation |
| PyTorch | 2.14.0+**cu130** — `cuda.is_available()` True, **verified by a real matmul** |
| Node / npm | v24.19.0 / 11.17.0 (present, unused by the current frontend) |
| transformers / sklearn / numpy / scipy | 5.17.0 / 1.9.1 / 2.5.3 / 1.18.1 |
| optuna | 5.0.0 |
| tree-sitter (+c, cpp, python, java, javascript) | 0.26.0 |
| fastapi / pydantic-settings / httpx | 0.141.1 / 2.15.0 |
| **torch_geometric** | **NOT INSTALLED** — required for GATv2 (Phase 10) |

**GPU note.** During the previous session the CUDA primary context wedged after
~4 h of sustained load (`cuDevicePrimaryCtxRetain` returning 999) while the GPU
was idle and cool. It recovered when the holding processes were torn down. This
is a known risk for long runs on this machine; per-epoch and mid-epoch
checkpointing with verified resume is the mitigation.

---

## 2. Phase status

| Phase | Area | Status | Evidence / blocker |
|---|---|---|---|
| 1 | Project inspection | **VERIFIED** | This document, `docs/ARCHITECTURE.md`, `docs/IMPLEMENTATION_PLAN.md` |
| 2 | Architecture | **VERIFIED** | Structure documented in ARCHITECTURE.md; end-to-end API + frontend run live on 29 Nov |
| 3 | Backend API | **VERIFIED** | All endpoints incl. `/analyze/repository` (ZIP, zip-bomb/traversal safe), `/analysis/{id}`, `/analyses`, stats, report, delete; SQLite store; 59 API tests + live HTTP run |
| 4 | AST / CFG / DFG / CPG | **VERIFIED** | CFG+DFG rewritten language-aware after measurement showed Java/JS CFG empty and Python DFG ~empty; 13 languages since 30 Nov; 346 per-construct tests; linking made linear (109 KB: 140 s -> 1.6 s) |
| 5 | Rules engine | **VERIFIED** | Per-language corpus (87 vulnerable / 45 safe samples, all 13 languages); gaps closed (CWE-502, CWE-79, named weak crypto); two false positives fixed 30 Nov (SQL keyword substrings, `model.eval()`); PrimeVul re-measured at `5bf1dc2`: F1 0.0625; CrossVul: chance level |
| 6 | Taint analysis | **VERIFIED** | Unit tests + corpus; parameterized-SQL false positive fixed (string masking, argument-aware sinks) |
| 7 | Dataset + leakage control | **VERIFIED** | PrimeVul downloaded, checksummed, read-only; 7-dimension audit; leakage found and removed |
| 8 | ML preprocessing | **VERIFIED** | 174,432 train / 25,430 valid / 25,911 test chunked; truncation quantified |
| 9 | ML baseline | **VERIFIED** | CodeBERT (**not** GraphCodeBERT). 6 epochs, 0 crashes, best val PR-AUC 0.1801 (epoch 5); served by the API |
| 10 | GATv2 | **NOT IMPLEMENTED** | `backend/ml/graphs/` and `backend/ml/embeddings/` contain only empty `__init__.py` |
| 11 | Security-aware graph | **PARTIAL** | `cpg_vulnerability_service.py` (124 lines) links findings to CPG nodes; no ablation |
| 12 | Hybrid detection | **VERIFIED** | ML OR rules F1 0.2218, ML AND rules precision 0.2985; none beats ML alone on F1 |
| 13 | Training + memory tooling | **VERIFIED** | Overfit test, memory probe, checkpoint/resume all verified on real data |
| 14 | Hyperparameter tuning | **VERIFIED** | 4 Optuna trials on real data; best config selected |
| 15 | Threshold + calibration | **VERIFIED** | Final checkpoint, validation only: threshold 0.0600, Platt adopted, isotonic rejected by the ranking guard |
| 16 | Experimental design | **PARTIAL** | Baselines, hybrids, calibration ablation, error and overlap-sensitivity analyses done; chunking/pooling ablations and multiple seeds not run |
| 17 | Test evaluation | **VERIFIED** | Scored once: F1 0.2332, PR-AUC 0.1632, MCC 0.2187 (`reports/FINAL_EVALUATION.md`) |
| 18 | Explainability | **PARTIAL** | Findings carry severity, confidence, location, remediation; no model-side attribution |
| 19 | Frontend | **VERIFIED** | Every page backed by the API: dashboard, analyze, results/details (`?id=`), history (filters, pagination, delete), reports (Markdown/JSON), repository upload. Navigation fixed (all links were `#`); fake sign-in form removed; import/link guards in tests |
| 20 | Documentation | **VERIFIED** | `reports/` holds the dataset card, experiment protocol, reproducibility, research contribution and audit; README documents setup, API and coverage |
| 21 | Testing | **VERIFIED** | **899 passing**, CPU-only, plus 11 opt-in (1 real-checkpoint, 10 browser); all run in CI (GitHub Actions) on every push |
| 22 | Git + security | **VERIFIED** | No datasets, checkpoints or secrets tracked; debug off by default, generic 500s, optional API key, per-IP rate limit, CORS without credentials |
| 24 | CLI + CI/CD | **VERIFIED** | `codesentinel` CLI (pip-installable), GitHub Action + Code Scanning upload, pre-commit hook, Docker image; CI green on all 7 jobs |
| 23 | Completion audit | **VERIFIED** | `reports/COMPLETION_AUDIT.md`, updated 30 Nov |

---

## 3. What is genuinely done and measured

Real PrimeVul results obtained so far (no synthetic numbers in this section):

| Item | Value |
|---|---|
| Dataset | train 184,427 / valid 25,430 / test 25,911 · ~3% positive |
| Leakage found | **796 test + 1,310 valid** functions were whitespace-variants of training functions |
| Leakage removed | 2,324 train records (1.3%); train↔valid and train↔test now clean on all 7 dimensions |
| Chunking | 298,192 train chunks, mean 1.71/function |
| Truncation | 2.57% of functions, but **22.5% of all tokens**; **vulnerable truncate 19.24% vs benign 2.43% (train), 20.86% vs 2.40% (test)** |
| Class imbalance | 30.43:1 measured on the cleaned training split; training used `pos_weight` 10.0 on the 10:1 undersampled set |
| Rules-only baseline (full test) | P 0.1132 · R 0.0432 · **F1 0.0625** · PR-AUC 0.0305 (chance 0.0268); 0.1065 / 0.0378 before the 30 Nov false-positive fixes |
| Taint-only baseline (full test) | Flags 4 / 25,911 functions, **zero** true positives — no signal |
| Best tuned config | lr **1.827e-05**, dropout 0.480, wd 0.0732, warmup 0.090 → **val PR-AUC 0.1387** |
| Throughput | 10.5 functions/s at batch 8 + gradient checkpointing (2.5 GB peak) |

| **CodeBERT, test (once)** | P 0.1739 · R 0.3540 · **F1 0.2332** · PR-AUC **0.1632** · MCC 0.2187 · ROC-AUC 0.8348 |
| CodeBERT, validation (epoch 5) | PR-AUC 0.1801 · F1 0.2603 at the frozen threshold |
| Error analysis | recall 0 below 360 chars, 0.57 in the longest decile; tensorflow 0.69, linux 0.06 |

---

## 4. Critical gaps

### 4.1 Model limitations (measured)

The model is a ranking signal, not a verdict: no threshold reaches 50%
precision, and recall is near zero for short functions (length bias). The API
therefore shows its score beside the rule findings and never lets it change
the security score. One seed only; no confidence interval.

### 4.2 GATv2 does not exist

Phase 10 is descoped and documented as NOT IMPLEMENTED
(`reports/RESEARCH_CONTRIBUTION.md` §4). The language-aware CFG/DFG built this
session is a prerequisite such a model would need, but no graph model, graph
tensors or `torch_geometric` code exists.

### 4.3 GraphCodeBERT vs CodeBERT

The brief specifies GraphCodeBERT; the implementation uses
`microsoft/codebert-base`. Deviation justified in
`reports/RESEARCH_CONTRIBUTION.md` §3.

### 4.4 Resolved this session (29 Nov 2026)

| Gap | Resolution |
|---|---|
| No persistence; `/analysis/{id}`, `/analyze/repository` missing | SQLite store, retrieval/list/stats/report/delete endpoints, ZIP repository analysis |
| History / reports / repository pages unimplemented | All wired to the API; dashboard was a copy of the sign-in page, now real |
| All sidebar links were `href="#"`; sign-in form posted nowhere | Navigation wired; form replaced by an honest entry panel |
| CFG empty for Java/JS, partial for Python | Language-aware CFG, 70 tests |
| DFG missed call arguments, Python, parameters; shared scope | Language-aware DFG, 57 tests |
| Analysis quadratic in file size | Span indexes: 109 KB 140 s -> 1.6 s, output verified identical |
| Detector gaps / false positives per language | Rules + taint fixes, 54-sample corpus |
| `requirements.txt` not installable; missing tree-sitter-java, python-multipart | Split app / ml / dev requirements, verified in a clean venv |

---

## 5. Possible next steps (beyond the planned scope)

1. Repeat training with 2-3 seeds for a confidence interval (~12 h GPU each).
2. Address the length bias (length-stratified or length-matched sampling).
3. Chunking/pooling ablations (attention pooling is already implemented).
4. GATv2 / GraphCodeBERT, which remain NOT IMPLEMENTED.
5. A labelled non-C/C++ dataset, so languages outside CrossVul/C/C++ can be measured.
