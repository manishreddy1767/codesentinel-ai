# CodeSentinel-AI — Progress Report

**Date:** 2 Dec 2026
**Repository:** `manishreddy1767/codesentinel-ai`, branch `main`
**Prepared for:** the project owner and anyone reviewing the project's state

This report says what is finished, what is measured, and what is still left,
with an estimate for each remaining item. Every number comes from command
output in this repository; the detailed evidence is in the documents linked in
§8.

---

## 1. Summary

The application and first-round model evaluations are complete. Required
follow-up experiments remain:

1. **The application** — API, analysis for 13 languages, detectors, result
   storage, reports, and a frontend backed by the live API.
2. **Baseline ML** — the PrimeVul C/C++ model and six-language CrossVul model
   have each completed their documented one-time test evaluation.

PrimeVul test: **F1 0.2332, PR-AUC 0.1632**. The six-language commit-split
test: **F1 0.2335, PR-AUC 0.1643**. These are different datasets and are not
directly comparable.

**Update, 30 Nov 2026:** analysis for eight more languages — TypeScript, Go,
Rust, C#, PHP, Ruby, Kotlin and Swift — is done (item 6 in §5), so the analyzer
now covers 13 languages.

**Still required:** meet the detector discrimination target, address model
length bias, complete chunking/pooling ablations and multi-seed evaluation,
and reproduce on a second machine if one is available. Optional graph research
is deferred. A fresh project-disjoint multi-language split is prepared; its
test remains unscored.

### By the numbers

| | |
|---|---|
| Commits | 122 in total, 79 in the 29–30 Nov sessions |
| Languages analyzed | **13** |
| Backend application code | 35 files, 7,322 lines |
| ML pipeline code | 43 files, 8,678 lines |
| Frontend | 9 pages, 10 JS modules |
| Tests | **899 passing** plus 11 opt-in (1 real-checkpoint, 10 browser), 32 test files, 7,733 lines |
| Model training | 6 epochs, ~12.5 h on an RTX 3050 Laptop GPU, 0 crashes |
| Test split evaluations | **1** (recorded in an append-only ledger) |

---

## 2. What is done

### 2.1 Backend API — complete

| Endpoint | Purpose | Tests |
|---|---|---|
| `GET /health` | service, storage, per-language parser and ML-model status | yes |
| `GET /supported-languages` | languages, file extensions, parser availability | yes |
| `POST /analyze` | analyze a code snippet | yes |
| `POST /analyze/file` | analyze one uploaded file (≤ 1 MB) | 7 |
| `POST /analyze/repository` | analyze every source file in a ZIP (≤ 20 MB, 500 files) | 16 |
| `GET /analyses`, `/analyses/stats` | history with filters and paging; totals | yes |
| `GET /analysis/{id}` | a stored analysis, exactly as first returned | yes |
| `GET /analysis/{id}/report` | download as Markdown or JSON | yes |
| `DELETE /analysis/{id}` | delete a stored analysis | yes |

- **Storage:** SQLite. Findings are stored; source code never is, only its
  SHA-256.
- **Safety:** uploads are parsed, never executed. ZIP handling is tested
  against zip bombs, path traversal, symlinks and vendored directories.
- **Resilience:** if storage fails, the analysis is still returned (marked
  `stored: false`); if the model is unavailable, the rest of the analysis is
  unaffected.

### 2.2 Code analysis — complete for 13 languages

C, C++, Java, JavaScript, TypeScript, Python, Go, Rust, C#, PHP, Ruby, Kotlin
and Swift are parsed with tree-sitter and turned into a code property graph.
The last eight were added on 30 Nov 2026:

| Component | State | Tests |
|---|---|---|
| AST | verified against tree-sitter; every CFG/DFG sample parses without errors in all 13 | in CPG, CFG, DFG tests |
| Control-flow graph | language-aware over all 13 grammars, with positional fallbacks where a grammar has no field names | 199 |
| Data-flow graph | 13 languages, incl. PHP `$x`, Go receivers, Kotlin/Swift positional parts | 120 |
| Code property graph | linking made linear: a 109 KB file went from 140 s to 1.6 s, output identical | 27 |

Covered constructs: if/else/elif, while, do-while, C-style and range for
loops, break/continue, return, throw/raise, try/catch/finally, declarations,
plain/compound/destructuring assignment, and module-level code.

### 2.3 Detectors — complete; measured on real data for C/C++

- **Rules engine:** command injection, SQL injection, code eval, unsafe
  deserialization, DOM XSS, buffer overflow, format string, weak crypto,
  hardcoded secrets — plus, for the eight added languages, file inclusion,
  TLS verification off, unsafe Rust and Go format strings. A 132-sample
  corpus (87 vulnerable, 45 safe) covering all 13 languages guards against
  regressions and false positives.
- **Taint engine:** source-to-sink flows with string-literal masking and
  argument-aware sinks (fixed a parameterized-SQL false positive).
- **Measured on PrimeVul test (C/C++):** rules F1 0.0625 (0.1065 before two
  false-positive fixes on 30 Nov); taint flags 4 of
  25,911 functions with 0 true positives, because its rules target injection
  while PrimeVul is mostly memory-safety bugs.

### 2.4 Frontend — complete

Dashboard, analyze code, results, vulnerability details, history (filters,
paging, delete), reports (downloads) and repository upload. Every page uses
the live API, and there is no sample or placeholder data anywhere (enforced
by a test). All dynamic content is rendered with `textContent`, never
`innerHTML`, so analyzed code cannot inject HTML (also enforced by a test).

### 2.5 Dataset and ML pipeline — complete

| Step | Result |
|---|---|
| Dataset | PrimeVul, official release, checksummed, read-only |
| Leakage audit (7 dimensions) | **796 test and 1,310 validation functions** were near-copies of training functions |
| Leakage removal | 2,324 training records removed; train↔test now clean |
| One-command rebuild | `scripts/rebuild_data.sh`; reproduced every count exactly on 29 Nov |
| Chunking | 298,192 chunks; long functions capped at 8 chunks |
| Tuning | 4 Optuna trials on validation PR-AUC |
| Training | 6 epochs, 1 attempt, **0 crashes**; best epoch 5 |
| Threshold + calibration | fixed on validation only: threshold 0.060, Platt calibration |
| Test evaluation | **once** |
| Baselines, hybrids, error and sensitivity analyses | done from saved predictions |

### 2.6 Model in the application — complete (C/C++)

The trained model scores every C/C++ function in `/analyze` and
`/analyze/file`. The score appears in its own panel on the results page and in
the Markdown report. It never creates findings or changes the security score
(reasons in §3). Measured on CPU: about 11.5 s for the first request (model
load), then about 0.3 s per request. Other languages are reported as "not
scored".

### 2.7 Documentation and process — complete

Final evaluation, completion audit, reproducibility guide, experiment protocol
with recorded deviations, dataset card, research-contribution assessment,
project status and README are all current. Commits are authored as
manishreddy1767 and pushed to GitHub. No datasets, model files, databases or
secrets are tracked in git.

---

## 3. Results

PrimeVul test split: 25,911 functions, 695 vulnerable (2.68%).

| Detector | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| **CodeBERT (this project)** | 0.1739 | 0.3540 | **0.2332** | **0.1632** |
| Rules engine | 0.1132 | 0.0432 | 0.0625 | 0.0305 |
| Taint engine | 0.0000 | 0.0000 | 0.0000 | 0.0268 |
| Model OR rules | 0.1587 | 0.3683 | 0.2218 | — |
| Model AND rules | 0.2985 | 0.0288 | 0.0525 | — |
| CodeBERT, PrimeVul paper | — | — | 0.2086 | — |

What this means in practice:

- Of 695 vulnerable functions, the model found **246** and missed 449, with
  **1,169 false alarms**. About **one alert in six** is real.
- The model is **at or slightly above the published level** for this
  benchmark; every model in the PrimeVul paper, including 7B-parameter ones,
  scores F1 0.18–0.21.
- **Length bias:** the model found none of the vulnerable functions under 360
  characters, and 57% of those in the longest tenth. Short vulnerable
  functions are rarely flagged. This is the most important limitation, and the
  reason the score is advisory in the application.

Full analysis: `reports/FINAL_EVALUATION.md`.

---

## 4. Known limitations of what is built

These are not missing features but limits of the finished parts.

| Area | Limitation |
|---|---|
| Model | length bias; no threshold reaches 50% precision; C/C++ only; one training seed, so no confidence interval |
| Detectors | measured on real data for C/C++ only; taint finds nothing on PrimeVul; finding confidence values are heuristic, not calibrated |
| CFG/DFG | `switch` is a single node; no goto or labelled break; data flow is within one function and does not distinguish branches |
| Repository scans | do not include model scores |
| Storage | single-node SQLite; no user accounts or access control |
| Frontend | no automated browser test (rendering is tested in Node) |
| Configuration | `debug` defaults to `True`; CORS lists development origins only |
| Git history | one early commit (12 Sep) is authored under another name; removing it would mean rewriting published history |

---

## 5. What is left

### 5.1 Product work

| # | Item | What it involves | Estimate |
|---|---|---|---|
| 1 | ~~CLI~~ | **DONE 30 Nov** — `codesentinel scan` (file / directory / zip; text, JSON, SARIF 2.1.0, Markdown; `--fail-on`, `--min-severity`); `pip install .`; checked in CI | — |
| 2 | ~~CI~~ | **DONE 30 Nov** — GitHub Actions: tests on Ubuntu and Windows, browser e2e, CLI, Docker smoke test, full ruff lint (E, F, W, B, I, UP); all green | — |
| 3 | ~~CD / pull-request scanning~~ | **DONE 30 Nov** — `action.yml` (composite), self-scan workflow uploading SARIF to Code Scanning, pre-commit hook, `--exclude` and `codesentinel: ignore` | — |
| 4 | ~~Docker image~~ | **DONE 30 Nov** — one non-root container serving API + UI at `/ui/`, `docker compose up`, model optional | — |
| 5 | ~~Deployment hardening~~ | **DONE 30 Nov** — debug off with generic 500s, optional `API_KEY`, per-IP rate limit, CORS without credentials, settings-page connection panel | — |
| 6 | ~~More languages — analysis~~ | **DONE 30 Nov** — TypeScript, Go, Rust, C#, PHP, Ruby, Kotlin, Swift: grammars, CFG/DFG, rules, taint, 296 new tests | — |
| 7 | ~~Model scores in repository scans~~ | **DONE 30 Nov** — per-file scores under `ML_REPOSITORY_SECONDS`, summary and Model column | — |
| 8 | ~~Browser end-to-end tests~~ | **DONE 30 Nov** — 10 Playwright tests over every page, run in CI (Chromium) | — |

**Phase 1 (product work) is complete.** Scanning this repository with the new CLI also exposed two rule false positives (SQL keyword substrings; `model.eval()` read as `eval`); both are fixed and the baselines were re-measured — see `reports/FINAL_EVALUATION.md` §5.

**Phase 2 started (30 Nov).** Line-level CrossVul scoring is in place, and a first pass of
sanitizer-aware rules raised the held-out count of pairs where the vulnerable line is found from
69 to 114 (right CWE: 32 to 75); fixes now remove findings more often than they add them
(net +0.0138, PHP +0.0451). Taint coverage was then extended to framework sources and XSS sinks
in six languages (held-out taint located 12 -> 20 pairs). Remaining: the other languages up to
the 0.05 target, which needs cross-file data flow or a learned model. Details: `reports/CROSSVUL_EVALUATION.md` §4b–4c.

**Phase 3 started (30 Nov).** A function-level dataset was built from CrossVul's CVE fixes for
PHP, JavaScript, Python, Java, Ruby and Go (train 1,741 vulnerable / 33,045 benign; valid 821 /
12,951; test 842 / 13,316), split by fix commit, leakage-audited and cleaned
(`reports/MULTILANG_DATASET_CARD.md`). The first training run used the raw 19:1 class weight and
collapsed — by epoch 2 it scored every function the same (validation ROC-AUC 0.500) — so it was
stopped. The second run uses the PrimeVul recipe (benign functions undersampled to 10:1): epoch 1
reached validation PR-AUC 0.1310 against a 0.0596 chance rate, ROC-AUC 0.716. The
final six-epoch run selected epoch 3 and scored the original commit-based test
once (F1 0.2335, PR-AUC 0.1643).

**Follow-up evaluation data (2 Dec).** A separate project-disjoint split was
created from the cleaned functions and passed the strict leakage audit. It has
574/129/125 projects in train/validation/test; the test set has 9,396 functions
and remains unscored. Chunking and a train-only 10:1 file are ready for
controlled follow-up experiments.

**Length-bias experiment preparation (2 Dec).** The new training data includes
`char_length`; a train-only sampler can now preserve a 10:1 negative ratio
separately below and above 360 characters. The candidate contains all 2,273
positives and 22,730 sampled negatives. Efficacy has not yet been measured.

**Project-disjoint baseline complete (2 Dec).** Seed 42 finished six epochs
without crashes using global 10:1 undersampling. Best validation PR-AUC was
0.1480 at epoch 3 (always-positive baseline 0.0542); epochs 4–6 scored lower.
At threshold 0.05, validation recall was 0.9% for `<360` characters and 13.2%
for `>=360` characters, confirming a length-bucket gap on this validation
split.

**Length-stratified candidate complete (3 Dec).** Seed 42 completed six
epochs without crashes; epoch 3 was selected (validation PR-AUC 0.1179). At
threshold 0.05, short/long recall increased to 13.9% / 14.7%, from 0.9% /
13.2%. Overall PR-AUC declined from 0.1480 to 0.1179 (about 20.4%), exceeding
the 5% loss allowance. The candidate fails the acceptance target, and the
held-out test remains untouched. A moderated rebalancing strategy or a
different mitigation is needed before the frozen test evaluation.

**Seed-43 baseline repeat paused (3 Dec).** Sampling and training used seed
43. Training was stopped after the saved epoch-2, batch-11,250 checkpoint;
the resume checkpoint passed all 26 integrity checks. No final metrics are
available yet. Rerunning the same supervisor command resumes this run.

### 5.2 ML work

| # | Item | What it involves | Estimate |
|---|---|---|---|
| 9 | **Model for other languages** | **DONE 2 Dec** — six-language CrossVul model trained for six epochs with zero crashes; epoch 3 selected; one test evaluation: F1 0.2335, PR-AUC 0.1643; Go F1 0.3095, Java 0.2365, JavaScript 0.1395, PHP 0.2427, Python 0.2018, Ruby 0.2516 | optional API enablement and per-language policy review remain |
| 10 | **Reduce the length bias** | seed-42 length-stratified candidate completed; short recall rose to 13.9% but overall PR-AUC fell 20.4%, failing the 5% allowance; try moderated rebalancing or another mitigation before frozen held-out evaluation | further validation experiments needed |
| 11 | **Confidence intervals** | seed-43 baseline repeat is paused at a verified epoch-2 checkpoint; resume it, then repeat with seed 44 and report spread | ~5 h GPU per remaining seed |
| 12 | **Chunking/pooling ablations** | attention pooling is already implemented; needs runs | ~1–2 days of GPU |

Note: a new evaluation of a retrained model needs a fresh protocol entry. The
test split's one-shot budget has been spent on the current model.

### 5.3 Research items never built

| # | Item | Why it is not done | Estimate |
|---|---|---|---|
| 13 | **GATv2 graph model** | needs a graph pipeline over 174k functions, `torch_geometric`, a node/edge schema, batching and training | multi-week |
| 14 | **GraphCodeBERT** | needs token-aligned data-flow inputs the pipeline does not produce | ~1–2 weeks |
| 15 | **Model explainability** | the model says which function, not which line | ~1 week |

Without items 13–14, the originally proposed architectural contribution
(security-aware graph + GATv2) does not exist. A narrower empirical paper on
PrimeVul measurement practice (leakage audit, frozen-threshold protocol,
length-bias finding) is supported by what is built.

---

## 6. Recommended order

1. **CLI → CI → pull-request scanning** (about 1.5 days). This makes the tool
   usable outside the web page and protects the 899 tests on every change.
   *(Done 30 Nov.)*
2. **Deployment hardening and Docker** (about 1 day), if it will be hosted.
3. **Length-bias fix and extra seeds**, if the model's numbers are going into a
   paper.
4. Research items only if the original graph-model contribution is still the
   goal.

---

## 7. Risks

- **GPU stability:** earlier CUDA crashes happened on battery power (30 W
  limit). Long training runs need AC power; checkpoints every 250 batches and
  the supervisor make a crash cost minutes, not hours.
- **New-language work** often exposes gaps in the shared graph code, so the
  per-language estimates may run over for the first one or two.
- **Datasets for other languages** are smaller and noisier than PrimeVul;
  models trained on them may score lower than the C/C++ model.

---

## 8. Evidence

| Document | Contents |
|---|---|
| `reports/FINAL_EVALUATION.md` | all model and baseline results |
| `reports/COMPLETION_AUDIT.md` | every requirement with status and evidence |
| `reports/REPRODUCIBILITY.md` | environment and exact commands |
| `reports/EXPERIMENT_PROTOCOL.md` | the protocol and its three recorded deviations |
| `reports/DATASET_CARD.md` | dataset, leakage audit, imbalance |
| `reports/RESEARCH_CONTRIBUTION.md` | proposed vs built; measured claims |
| `PROJECT_STATUS.md` | phase-by-phase status |
| `artifacts/test_evaluations.jsonl` | the one-shot test ledger (local, not in git) |
