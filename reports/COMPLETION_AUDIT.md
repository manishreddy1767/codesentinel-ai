# CodeSentinel-AI — Completion Audit

**Last updated:** 2 Dec 2026
**Audit state:** application, model and Phase 1 tooling complete; Phase 2 first pass done (detectors locate the fixed line 65% more often on held-out data); Phase 3 multi-language model trained and evaluated once — see `reports/COMPLETION_GUIDE.md`

Status vocabulary, used strictly. No other words are used.

| Status | Meaning |
|---|---|
| **VERIFIED** | Implemented, tested, and executed on real data |
| **IMPLEMENTED BUT NOT VERIFIED** | Code exists and passes unit tests, but has not run on real data |
| **BLOCKED** | Cannot proceed; blocker named |
| **NOT IMPLEMENTED** | No code exists |
| **NOT RUN** | Implemented, not executed |

**Test suite: 899 passing**, plus 11 opt-in (1 real-checkpoint, 10 browser); CI runs all of them on every push (was 58 at project start, 205 at the start of the 29 Nov session). The skipped test scores with the real checkpoint and passes with `CODESENTINEL_ML_E2E=1`.

---

## 1. Requirement table

| Requirement | Status | Evidence | Remaining limitation |
|---|---|---|---|
| **Backend** |
| FastAPI service | VERIFIED | `main.py`, live server tested | — |
| `GET /health` | VERIFIED | version, storage, per-parser and ML-model checks; `degraded` when storage or a parser fails | — |
| `GET /supported-languages` | VERIFIED | 13 languages from one registry, parser availability probed | — |
| `POST /analyze` | VERIFIED | live HTTP run 29 Nov; result persisted; C/C++ functions scored by the real checkpoint (11.5 s cold, 0.27 s warm, CPU) | ML score is advisory and length-biased |
| `POST /analyze/file` | VERIFIED | 7 tests incl. traversal, binary, oversize | no archive support |
| `POST /analyze/repository` | VERIFIED | 16 tests incl. zip bomb, traversal, symlinks, vendored dirs, limits; live run | ZIP only; no git clone |
| `GET /analysis/{id}` | VERIFIED | SQLite store; list, stats, report (Markdown/JSON), delete; 39 tests | single-node SQLite, no auth |
| Pydantic validation | VERIFIED | 422 on bad language/empty code | — |
| CORS for `localhost:5500` | VERIFIED | preflight returns the origin | — |
| Malformed source handling | VERIFIED | returns 200, not 500 | — |
| No arbitrary code execution | VERIFIED | uploads parsed, never executed | — |
| **Static analysis** |
| AST extraction | VERIFIED | tree shape checked against tree-sitter; CPG tests in all 5 original languages; CFG/DFG tests parse all 13 | — |
| CFG construction | VERIFIED | language-aware over 13 grammars, positional fallbacks where fields are missing; 199 per-construct tests | `switch` opaque; no goto/labelled break; documented in module |
| DFG construction | VERIFIED | 13 languages (PHP `$x`, Swift identifiers, Go receivers, Kotlin positional parts); 120 tests | intraprocedural; flow-insensitive across branches |
| Code property graph | VERIFIED | 27 integrity tests; linking made linear (109 KB: 140 s to 1.6 s), output verified identical | — |
| Security-aware graph | IMPLEMENTED BUT NOT VERIFIED | `cpg_vulnerability_service.py` | links findings only; never a model input |
| 13 languages parse | VERIFIED | all report `parser_available: true`; live API run per language 30 Nov | — |
| **Rules and taint** |
| Rules engine | VERIFIED (on real data) | test split re-measured at `5bf1dc2` after two false-positive fixes: **F1 0.0625**, PR-AUC 0.0305 (was 0.1065 / 0.0378); per-language corpus (54 samples) | 1.41× chance only |
| Real-fix check (CrossVul) | VERIFIED | 9,923 CVE-fix pairs, 11 languages; dev/test split by commit; line-level scoring; sanitizer-aware rules: held-out vulnerable line located 69 -> 114 pairs | file-level precision still at chance; ≥ 0.05 discrimination only near in PHP |
| Taint engine | VERIFIED (on real data) | test split re-measured at `61aa9a2`: 4 flags / 25,911, **0 TPs**; parameterized-SQL false positive fixed 29 Nov | no measurable signal on PrimeVul |
| Deduplication | IMPLEMENTED BUT NOT VERIFIED | `deduplication_service.py` | — |
| Confidence scoring | IMPLEMENTED BUT NOT VERIFIED | `confidence_service.py` | not calibrated |
| **Dataset** |
| Official source + checksum | VERIFIED | SHA-256 in `data/raw_checksums.json` | — |
| Raw immutability | VERIFIED | read-only; re-verified after every stage | — |
| Leakage audit (7 dimensions) | VERIFIED | `artifacts/reports/leakage_raw.json` | normalized-hash finds copies, not clones |
| Leakage remediation | VERIFIED | 2,324 train records removed (1.3%) | valid↔test 14 functions remain |
| Test isolation | VERIFIED | ledger has exactly 1 entry (the final evaluation); every later analysis reads saved predictions | — |
| **ML pipeline** |
| Preprocessing | VERIFIED | 174,432 / 25,430 / 25,911, zero silent drops | — |
| Chunking | VERIFIED | 298,192 chunks, mean 1.71 | **22.5% token loss; vulnerable truncate 7.9-8.7x more than benign** |
| Dataset/collate | VERIFIED | real-batch shape + mask assertions | — |
| Model forward/backward | VERIFIED | gradients non-zero in all 197 encoder tensors | — |
| Memory probe | VERIFIED | measured grid on real GPU | — |
| Overfit test | VERIFIED | loss −89.8%, train F1 0.980 | — |
| Checkpoint + resume | VERIFIED | resumed at batch 2,501 with RNG restored | — |
| Training smoke test | VERIFIED | full metric suite, early stopping, best-restore | — |
| Hyperparameter tuning | VERIFIED | 4 Optuna trials → val PR-AUC **0.1387** | 1 epoch, 9k subsample only |
| **Final training** | VERIFIED | retrained from rebuilt data: 6 epochs, 1 attempt, 0 crashes; val PR-AUC 0.1315 → 0.1490 → 0.1642 → 0.1768 → **0.1801** → 0.1732; epoch 5 selected (16/16 checks) | one seed; not bit-reproducible |
| Threshold optimisation | VERIFIED | re-derived on the final checkpoint, validation only → threshold **0.0600** (calibrated scale), val F1 0.2603 | no threshold reaches 50% precision |
| Calibration | VERIFIED | Platt adopted (out-of-fold ECE 0.0298 → 0.0094); isotonic rejected by the ranking guard (−6.1% PR-AUC); test ECE 0.0092 | — |
| **Test evaluation** | VERIFIED | run once: **F1 0.2332**, PR-AUC **0.1632** (6.09× chance), P 0.1739, R 0.3540, MCC 0.2187 | length-biased: recall 0 below 360 chars |
| **Models** |
| GraphCodeBERT | NOT IMPLEMENTED | CodeBERT used instead | deviation documented in `RESEARCH_CONTRIBUTION.md` §3 |
| GATv2 | NOT IMPLEMENTED | `graphs/` is an empty package | scope impact documented §4 |
| Explainability (model-side) | NOT IMPLEMENTED | — | no attribution or attention analysis |
| Explainability (static) | IMPLEMENTED BUT NOT VERIFIED | severity, confidence, line, CWE, remediation, CPG links | not evaluated for usefulness |
| **Hybrid** |
| Rules + taint fusion | VERIFIED | `rules_taint` baseline measured | indistinguishable from rules alone |
| ML + rules fusion | VERIFIED | OR: F1 0.2218 (R 0.3683); AND: precision 0.2985; no hybrid beats ML alone on F1 | — |
| Multi-language dataset | VERIFIED | 6 languages from CrossVul CVE fixes; original commit split, audit + cleaning (165 train records); separate project-disjoint follow-up split built and strict-audited 2 Dec; dataset card | label noise; original model result still uses shared-project split |
| Multi-language model | VERIFIED | Run 2 completed six epochs with zero crashes; epoch 3 selected (validation PR-AUC 0.1479); test split scored once: F1 0.2335, PR-AUC 0.1643 | multi-language coverage still limited by small/noisy data |
| ML model in the API | VERIFIED | `ml_service.py`; per-function scores in `/analyze`, `/analyze/file`, results page and report; 37 tests + real-checkpoint E2E | advisory only; C/C++ only; not in repository scans |
| **Frontend** |
| Pages render | VERIFIED | 8 pages | — |
| **API integration** | VERIFIED | every page wired; navigation links and ES-module imports guarded by tests | — |
| Loading / error / empty states | VERIFIED | all handled in `analyze-page.js` | — |
| No fabricated results | VERIFIED | ~1,150 lines removed; enforced by test | — |
| Safe rendering | VERIFIED | `textContent` only; enforced by test | — |
| Language list from backend | VERIFIED | populated from `/supported-languages` | — |
| History / reports / repository pages | VERIFIED | history (filters, paging, delete), reports (downloads), repository upload, dashboard; 10 Playwright browser tests in CI | — |
| Settings: API connection | VERIFIED | base URL + API key saved and tested against the server | other settings controls are not wired yet |
| **Tooling and deployment** |
| CLI (`codesentinel scan`) | VERIFIED | file/dir/zip; text, JSON, SARIF 2.1.0, Markdown; `--fail-on`, `--exclude`, inline suppression; 16 tests; pip install checked in CI | `--ml` needs a source checkout |
| CI | VERIFIED | GitHub Actions: pytest Ubuntu + Windows, browser e2e, CLI, Docker smoke test, full ruff lint; all green | — |
| PR scanning | VERIFIED | `action.yml`; self-scan uploads SARIF to Code Scanning; pre-commit hook | — |
| Docker | VERIFIED | one non-root container, API + UI at `/ui/`; built and smoke-tested in CI | not built on this laptop (no Docker) |
| Hardening | VERIFIED | debug off, generic 500s with error ids, optional API key, per-IP rate limit, CORS without credentials; 20 tests | rate limit per socket address (use the proxy's behind a proxy) |
| **Process** |
| Git hygiene | VERIFIED | no datasets, checkpoints, DBs or secrets tracked | — |
| Reproducibility docs | VERIFIED | `REPRODUCIBILITY.md`; requirements split and installed in a clean venv | not reproduced on a second machine |
| Dataset card | VERIFIED | `reports/DATASET_CARD.md` | — |
| Experiment protocol | VERIFIED | `reports/EXPERIMENT_PROTOCOL.md` | — |

---

## 2. The twenty audit questions

| # | Question | Answer |
|---|---|---|
| 1 | Backend fully functional? | **YES** — all planned endpoints plus list/stats/report/delete, with persistence. |
| 2 | Frontend integrated? | **YES** — every page reads from or writes to the live API; no sample data anywhere. |
| 3 | Supported languages tested? | **YES (corpus), PARTIAL (scale)** — graphs and detectors tested per language; C/C++ is still the only language measured on a real dataset. |
| 4 | Rules engine tested? | **YES** — unit tests plus full-test-split measurements (F1 0.0625 after 30 Nov fixes) and CrossVul (chance level). |
| 5 | Taint analysis tested? | **YES** — and the honest result is that it finds nothing on PrimeVul (0 TPs in 25,911). |
| 6 | AST/CFG/DFG tested? | **YES** — 319 per-construct tests across all 13 languages; writing them exposed and fixed empty Java/JS CFGs and a near-empty Python DFG. |
| 7 | Security-aware graph implemented? | **PARTIAL** — built and used to attach findings to nodes; never used as a model input, so its value is unmeasured. |
| 8 | GraphCodeBERT implemented and tested? | **NO** — CodeBERT is used. Reason: GraphCodeBERT needs token-aligned data-flow inputs this pipeline does not produce; loading its weights without them would be the label without the mechanism. |
| 9 | GATv2 implemented and tested? | **NO** — not implemented. `backend/ml/graphs/` is empty; `torch_geometric` is not installed. |
| 10 | Real training completed? | **YES** — 6 epochs, 0 crashes; best validation PR-AUC 0.1801 at epoch 5. |
| 11 | Hyperparameter tuning completed? | **YES** — 4 Optuna trials on real data. Small budget (1 epoch, 9k subsample) forced by the 4 GB GPU. |
| 12 | Threshold optimisation completed? | **YES** — on validation, on the final checkpoint, frozen before test was read. |
| 13 | Calibration completed? | **YES** — Platt adopted; test ECE 0.0092 confirms it transfers. |
| 14 | Test split evaluated correctly? | **YES** — scored once (ledger: 1 entry) with a validation-frozen policy; F1 0.2332 vs published CodeBERT 0.2086. |
| 15 | Baselines compared fairly? | **YES** — same 25,911 functions, same labels; model F1 0.2332 vs rules 0.0625 vs taint 0.0000. |
| 16 | Ablations completed? | **PARTIAL** — calibration ablation, hybrids, truncation/length/project error analysis and overlap sensitivity done. Graph ablations impossible without a graph model; chunking/pooling ablations not run. |
| 17 | Distribution shift considered? | **YES** — measured and documented: train is CWE-119/20/264 (linux/Chrome/qemu), test is CWE-617 (vim/gpac/tensorflow). |
| 18 | Explainability available? | **PARTIAL** — static evidence (line, CWE, severity, confidence, remediation, CPG links) is returned and rendered. No model-side attribution. |
| 19 | Results reproducible? | **PARTIAL** — seeds fixed, checksums recorded, env captured, exact commands logged. Not reproduced on a second machine; two CUDA crashes mean run-to-run stability is not guaranteed. |
| 20 | Suitable for preparing a research paper? | **YES for a narrower empirical paper, NO for the originally proposed one.** The measurements (leakage audit, frozen-threshold protocol, length-bias finding) support a paper on PrimeVul measurement practice; the security-aware graph + GATv2 contribution does not exist. |

---

## 3. Every NO or PARTIAL, with the remaining work

| Item | Why | Remaining work |
|---|---|---|
| Language coverage (Q3) | Only C/C++ measured on real data | A labelled multi-language dataset |
| Security graph (Q7) | Never a model input | Requires the graph model; see Q9 |
| GraphCodeBERT (Q8) | Needs token-aligned DFG | Offline DFG extraction + re-chunk + re-tune + retrain (multi-day) |
| GATv2 (Q9) | Not implemented | Offline graph pipeline over 174k functions, node/edge schema, batching, training, evaluation (multi-day) |
| Ablations (Q16) | Graph ablations impossible | Chunking/pooling ablations ~4 h; graph ablations blocked on Q9 |
| Reproducibility (Q19) | Single machine | `REPRODUCIBILITY.md` + a second-machine run (~2 h + access) |
| Seeds (Q19) | One training run | Repeat with 2–3 seeds for a confidence interval (~12 h GPU each) |
| Length bias | Model recall is 0 below 360 chars | Length-stratified sampling or a length-matched training set |

---

## 4. Statement of completeness

**The planned application and evaluation are complete.** The originally
proposed graph-model research contribution is not, and no part of this audit
should be read as claiming otherwise.

What is genuinely finished and measured: the data pipeline, the leakage audit
and its remediation, the training/tuning infrastructure, the non-ML baselines,
the complete backend API with persistence, the language-aware graph
construction, the per-language detectors, the fully integrated frontend, the
trained CodeBERT model served by the API, its frozen decision policy, the
single test evaluation (F1 0.2332, PR-AUC 0.1632), the hybrid comparison and
the error analysis.

What is not: the graph model and every experiment that depends on it,
multi-seed confidence intervals, and measurement on a non-C/C++ dataset.

Two proposed components — **GraphCodeBERT** and **GATv2** — are **NOT
IMPLEMENTED**, and their absence removes the originally proposed architectural
contribution. That is recorded in `reports/RESEARCH_CONTRIBUTION.md` §3–4
rather than worked around.
