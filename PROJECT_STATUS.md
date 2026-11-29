# CodeSentinel-AI — Project Status

**Last updated:** 29 Nov 2026

> ## 29 NOV 2026 — APPLICATION COMPLETE; ML EVALUATION BLOCKED ON THIS CHECKOUT
>
> **Application side: complete and tested.** Persistence (SQLite), all six
> planned endpoints plus stats/report/delete, repository (ZIP) analysis, and
> every frontend page wired to real data. CFG and DFG now work for all five
> languages (Java/JS had empty CFGs; Python's DFG was a single node), analysis
> is ~80x faster on large files (was quadratic), and per-language detector
> gaps and false positives found by a corpus probe are fixed.
> **452 tests pass** (was 205 at the start of the session).
>
> **ML side: blocked here, not abandoned.** This checkout
> (`Downloads/codesentinel-ai`) has no `data/`, no `artifacts/` and no
> `best_codebert.pt`; a search of the whole C: drive found no checkpoint or
> decision policy. The 6-epoch run described in the previous status (val
> PR-AUC 0.1450 at epoch 3) therefore cannot be continued or evaluated from
> this directory. Finishing Phases 15-17 needs either the original working
> directory, or a rebuild: PrimeVul download -> preprocessing -> training
> (~10 h on the 4 GB GPU, AC power) -> threshold/calibration -> one test
> evaluation. Commands: `reports/REPRODUCIBILITY.md`.
>
> **Test split: still never evaluated.** No test-set model metric exists.
>
> **Baselines need re-measuring before they are quoted against current
> code.** Rules F1 0.1065 / taint 4 flags were measured at `4038aea`. This
> session changed the taint engine (string-literal masking, argument
> splitting) and added rules; C/C++ rule behaviour is unchanged apart from
> name-selected crypto patterns, but taint results on PrimeVul may differ.

---

## 1. Environment (inspected 19 Sep 2026)

| Item | Value |
|---|---|
| OS / shell | Windows 11 Home Single Language · MINGW64 (Git Bash) + PowerShell |
| CPU | AMD Ryzen 7 5800H — 8 cores / 16 threads |
| RAM | 15.3 GB |
| Disk free (C:) | 250.6 GB |
| GPU | NVIDIA RTX 3050 Laptop — **4.0 GiB VRAM**, capability 8.6, bf16 supported |
| Python | 3.14.3 (`.venv`) — 29 Nov checkout: torch 2.15.0+cpu, used for the test suite only |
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
| 4 | AST / CFG / DFG / CPG | **VERIFIED** | CFG+DFG rewritten language-aware after measurement showed Java/JS CFG empty and Python DFG ~empty; 154 per-construct tests across 5 languages; linking made linear (109 KB: 140 s -> 1.6 s) |
| 5 | Rules engine | **VERIFIED** | Per-language corpus (35 vulnerable / 19 safe samples, all 5 languages); gaps closed (CWE-502, CWE-79, named weak crypto); PrimeVul baseline needs re-measuring |
| 6 | Taint analysis | **VERIFIED** | Unit tests + corpus; parameterized-SQL false positive fixed (string masking, argument-aware sinks) |
| 7 | Dataset + leakage control | **VERIFIED** | PrimeVul downloaded, checksummed, read-only; 7-dimension audit; leakage found and removed |
| 8 | ML preprocessing | **VERIFIED** | 174,432 train / 25,430 valid / 25,911 test chunked; truncation quantified |
| 9 | ML baseline | **BLOCKED** | CodeBERT (**not** GraphCodeBERT). Final run reached epoch 3 (val PR-AUC 0.1450) in the original working dir; checkpoint not present in this checkout |
| 10 | GATv2 | **NOT IMPLEMENTED** | `backend/ml/graphs/` and `backend/ml/embeddings/` contain only empty `__init__.py` |
| 11 | Security-aware graph | **PARTIAL** | `cpg_vulnerability_service.py` (124 lines) links findings to CPG nodes; no ablation |
| 12 | Hybrid detection | **BLOCKED** | `compare_baselines.py` built; needs the test predictions (Phase 17) |
| 13 | Training + memory tooling | **VERIFIED** | Overfit test, memory probe, checkpoint/resume all verified on real data |
| 14 | Hyperparameter tuning | **VERIFIED** | 4 Optuna trials on real data; best config selected |
| 15 | Threshold + calibration | **BLOCKED** | Run on the epoch-1 model (stale); must be re-derived on the final checkpoint, which is not in this checkout |
| 16 | Experimental design | **PARTIAL** | Baselines done; ablations not run |
| 17 | Test evaluation | **NOT RUN** | **Test split has never been evaluated — guarantee intact.** Blocked on Phase 15 |
| 18 | Explainability | **PARTIAL** | Findings carry severity, confidence, location, remediation; no model-side attribution |
| 19 | Frontend | **VERIFIED** | Every page backed by the API: dashboard, analyze, results/details (`?id=`), history (filters, pagination, delete), reports (Markdown/JSON), repository upload. Navigation fixed (all links were `#`); fake sign-in form removed; import/link guards in tests |
| 20 | Documentation | **VERIFIED** | `reports/` holds the dataset card, experiment protocol, reproducibility, research contribution and audit; README documents setup, API and coverage |
| 21 | Testing | **VERIFIED** | **452 passing, 1 skipped**, CPU-only, from a clean venv built from `requirements.txt` |
| 22 | Git + security | **VERIFIED** | No datasets, checkpoints or secrets tracked; `.gitignore` covers `data/`, `artifacts/`, `*.pt` |
| 23 | Completion audit | **PARTIAL** | `reports/COMPLETION_AUDIT.md` updated 29 Nov; final once Phase 17 runs |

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
| `pos_weight` | 30.4292, measured from the cleaned training split |
| Rules-only baseline (full test) | P 0.1213 · R 0.0950 · **F1 0.1065** · PR-AUC 0.0378 (chance 0.0268) |
| Taint-only baseline (full test) | Flags 4 / 25,911 functions, **zero** true positives — no signal |
| Best tuned config | lr **1.827e-05**, dropout 0.480, wd 0.0732, warmup 0.090 → **val PR-AUC 0.1387** |
| Throughput | 10.5 functions/s at batch 8 + gradient checkpointing (2.5 GB peak) |

**No test-set model metric exists.** Any such number would be fabricated.

---

## 4. Critical gaps

### 4.1 No final model in this checkout

Phases 9, 12, 15 and 17 depend on the final checkpoint. It exists only in the
original working directory (not found on this machine). Until it is restored
or retrained, no threshold, calibration or test metric can be produced, and
none is claimed.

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

## 5. Immediate next actions

1. **Restore or rebuild the final checkpoint** — copy the original
   `artifacts/` and `data/` into this checkout, or rerun the pipeline
   (`reports/REPRODUCIBILITY.md`).
2. **Re-derive the decision policy** on that checkpoint (validation only).
3. **One test evaluation**, then the hybrid comparison and baselines.
4. **Re-measure the rules/taint PrimeVul baselines** at the current commit.
5. Finalise `reports/COMPLETION_AUDIT.md`.
