# CodeSentinel-AI — Guide to Completing the Project

## Step 1 progress — 2 Dec 2026

**Environment and dataset preparation complete.**

- Recreated `.venv` with Python 3.14.3.
- PyTorch 2.14.1+cu130 installed; a real CUDA 13.0 matmul verified successfully.
- CrossVul v2.0 archive downloaded from Zenodo, with all 28,653 ZIP entries
  readable and MD5 `aa95465e9dc98ce222ab2f3aa7af5997` verified.
- Rebuilt the multi-language function dataset for PHP, JavaScript, Python,
  Java, Ruby and Go.
- Raw audit found 165 training records overlapping validation/test on
  normalized code. Those records were removed only from training.
- Cleaned train/valid/test totals are 34,786 / 13,772 / 14,158 functions.
- The cleaned training split contains 1,741 vulnerable and 33,045 benign
  functions.
- Chunking produced 50,574 train chunks, 20,408 valid chunks and 20,815 test
  chunks.
- The 10:1 training file retains all 1,741 positives and 17,410 negatives.
- GPU memory probe passed on the RTX 4050: batch 2 / chunk micro-batch 2 /
  gradient accumulation 4 is the largest verified worst-case configuration,
  measured at 3,679 MiB peak with an effective batch of 8.
- A 48-sample balanced GPU overfit gate passed: loss fell 91.4% and train F1
  reached 1.0000, confirming gradients, optimiser updates and label alignment.
- Run 2 completed in one attempt with zero crashes across six epochs.
- The best checkpoint was epoch 3: validation PR-AUC 0.1479 and tuned validation
  F1 0.2273.
- The epoch-3 checkpoint passed all 16 integrity checks in a fresh process.
- Validation-only threshold selection froze F1 threshold 0.1200 and adopted
  Platt calibration.
- The untouched test split was scored exactly once. Overall F1 was 0.2335,
  PR-AUC 0.1643 and ROC-AUC 0.7354.
- Per-language test F1 / PR-AUC:
  Go 0.3095 / 0.1871, Java 0.2365 / 0.1657,
  JavaScript 0.1395 / 0.1719, PHP 0.2427 / 0.1977,
  Python 0.2018 / 0.1079, Ruby 0.2516 / 0.1652.
- The test result is stored in
  `artifacts/reports/multilang/test_report.json` and recorded once in
  `artifacts/test_evaluations.jsonl`.

**Status:** Step 1 complete. **Next:** evaluate remaining detector/model work
with a fresh project-disjoint protocol.

**Date:** 2 Dec 2026 · **State of `main`:** 122 commits, 899 tests passing · **Phase 1 done**
**Written for:** whoever finishes the project — the owner, a teammate, or a reviewer checking what "complete" means here

This guide lists every remaining piece of work, in the order it should be
done, with the files to touch, the commands to run, and how to know each step
is finished. What is already done is summarised first so the remaining work
has a clear starting point.

## Follow-up evaluation data — 2 Dec 2026

The original six-language run used commit-based splits with projects shared
across train, validation and test. To avoid reusing its already-scored test
set, a separate project-disjoint dataset was built for the remaining model
experiments:

- 828 projects assigned once: train 574, validation 129, test 125.
- After duplicate/conflicting-label removal: train 43,306 functions
  (2,273 vulnerable), validation 9,383 (509 vulnerable), test 9,396
  (501 vulnerable).
- Strict leakage audit passed: no code, normalized-code, identity, commit or
  project overlap between splits.
- Chunking and a train-only 10:1 undersampled training file are prepared.
- The new test split has **not** been scored. It is reserved for the frozen
  follow-up protocol.

Implementation: `backend/ml/preprocessing/project_disjoint_split.py`;
summary and audit: `data/multilang/project_split/processed/project_split_summary.json`
and `artifacts/reports/multilang/project_split_leakage.json` (local,
git-ignored artifacts). Tests: 3 passed; Ruff passed.

## Length-bias experiment preparation — 2 Dec 2026

The fresh training split contains 571 vulnerable and 20,822 benign functions
under 360 characters, versus 1,702 vulnerable and 20,211 benign longer
functions. The existing global 10:1 undersampling does not preserve that ratio
within each length group.

Chunked records now carry `char_length`; the undersampler supports a 10:1
negative ratio independently below and above 360 characters. The candidate
training file retains all 2,273 positives, with 5,710 short and 17,020 long
negatives (25,003 records total). This is an experiment candidate, **not an
improvement claim**. The baseline run and length-aware run must be compared on
validation before the reserved test is used.

## Project-disjoint baseline run — 2 Dec 2026

The seed-42 baseline completed six epochs without crashes using global 10:1
negative undersampling. Epoch 3 was selected by validation PR-AUC (0.1480;
always-positive baseline 0.0542). At its F1-tuned threshold of 0.05, validation
F1 was 0.1442, precision 0.2250 and recall 0.1061. Epoch validation PR-AUCs
were 0.1349, 0.1439, 0.1480, 0.1215, 0.1311 and 0.1301.

This is the reference for the length-stratified candidate, not evidence that
length bias has been reduced. The project-disjoint test set remains unscored.
Run history and the selected checkpoint are local, git-ignored outputs under
`data/multilang/project_split/checkpoints/baseline_seed42/`; the run log is
`artifacts/logs/project_split_baseline_seed42.log`.

### Progress notifications

For the length-stratified training run, start the PowerShell watcher from the
repository root:

```powershell
.\scripts\watch_training_progress.ps1 -IntervalMinutes 15
```

It prints progress in the terminal and requests a Windows desktop balloon
notification every interval, including the latest validation PR-AUC and an
ETA when enough progress has been observed. It also prevents idle system
sleep while monitoring, but does not prevent sleep when the lid is closed or
the system is manually put to sleep. The sleep request is released when the
watcher stops. It stops when the training log or supervisor summary reports
completion. Windows notification settings may suppress desktop balloons;
terminal output remains available while the watcher is running.

The selected checkpoint was also measured by length on validation using its
validation-selected threshold of 0.05. For functions under 360 characters,
recall was 0.0093 (1/108) and PR-AUC 0.0556 (4,528 functions); for functions
at least 360 characters, recall was 0.1322 (53/401) and PR-AUC 0.1715
(4,855 functions). This documents the validation-set baseline gap; the
project-held-out test remains reserved.

## Length-stratified candidate run — 3 Dec 2026

The seed-42 candidate completed six epochs without crashes. Epoch 3 was
selected with validation PR-AUC 0.1179 and threshold 0.05. Compared with the
global-sampling baseline on the same validation split and threshold:

| Metric | Baseline | Length-stratified |
|---|---:|---:|
| Overall PR-AUC | 0.1480 | 0.1179 |
| Overall F1 | 0.1442 | 0.1555 |
| Recall, `<360` chars | 0.0093 (1/108) | 0.1389 (15/108) |
| Recall, `>=360` chars | 0.1322 (53/401) | 0.1471 (59/401) |
| PR-AUC, `<360` chars | 0.0556 | 0.0535 |
| PR-AUC, `>=360` chars | 0.1715 | 0.1623 |

The short-function recall increased substantially, but overall PR-AUC fell by
about 20.4%, exceeding the stated maximum 5% loss. This candidate therefore
does **not** meet the acceptance target. Results are validation-only; the
project-held-out test remains unscored.

## Seed-43 baseline repeat paused — 3 Dec 2026

The global-sampling baseline repeat used sampling seed 43 and training seed 43.
It was paused at the user's request immediately after saving the checkpoint
for epoch 2, batch 11,250. The resume checkpoint passed all 26 checks in
`scripts/verify_checkpoint.py`; the supervisor and progress watcher were
stopped. This partial run is not an evaluation result.

To continue later, rerun the same `scripts/train_supervised.py` command with
checkpoint directory
`data/multilang/project_split/checkpoints/baseline_seed43/`, log
`artifacts/logs/project_split_baseline_seed43.log`, train file
`data/multilang/project_split/chunked/primevul_train_chunked_under10_seed43.jsonl`,
and training seed 43. The supervisor resumes from `latest_checkpoint.pt`.

---

## 1. Where the project stands

| Area | State | Evidence |
|---|---|---|
| Backend API (analyze snippet / file / ZIP, history, stats, reports, delete, health) | done | `backend/app/api/`, API tests |
| Code analysis — AST, CFG, DFG, CPG in **13 languages** | done | 319 CFG/DFG tests |
| Rule + taint detectors in 13 languages | done | 132-sample corpus |
| Frontend (8 pages on the live API) | done | frontend tests |
| CodeBERT model, trained and tested once on PrimeVul | done | test F1 **0.2332**, PR-AUC **0.1632** |
| Model scores in the app (C/C++) | done | `ml_service.py`, 37 tests |
| Real-data check of the detectors in 11 languages (CrossVul) | done | `reports/CROSSVUL_EVALUATION.md` |

**Two findings shape the remaining plan:**

1. **The CodeBERT model works but is length-biased** — it finds none of the
   vulnerable functions under 360 characters (`reports/FINAL_EVALUATION.md`
   §7).
2. **The rule and taint detectors cannot tell a vulnerable file from its fixed
   version** — on 9,923 real CVE-fix pairs, precision and PR-AUC are at
   chance (0.50) in every language. They find risky APIs, but the one-line
   fix leaves those APIs in place.

So "complete" means three things: make the tool usable outside the web page
(Phase 1), make its findings trustworthy (Phase 2), and extend the model
beyond C/C++ (Phase 3). Phase 4 is optional research.

---

## 2. Roadmap at a glance

| Phase | Goal | Items | Estimate | Needs GPU |
|---|---|---|---|---|
| **1. Ship** | usable from the command line and CI, safe to host | CLI, CI, PR scanning, Docker, hardening, browser tests | **3–4 days** | no |
| **2. Trust** | detectors that separate vulnerable from fixed code | diff-aware evaluation, sanitizer-aware rules, more taint sources/sinks, repository ML scores | **4–6 days** | no |
| **3. Model** | model scores for more languages, less length bias | multi-language dataset, retrain, length fix, seeds | **2–3 weeks** | yes, ~12 h per run |
| **4. Research** (optional) | the originally proposed graph contribution | GATv2, GraphCodeBERT, explainability | **multi-week** | yes |
| **5. Close-out** | everything handed over | docs, second-machine run, paper | **2–3 days** | no |

Phases 1 and 2 are independent of each other and can run in parallel. Phase
3 should follow Phase 2's evaluation work, because the same diff-aware
scoring is used to judge the new model.

---

## 3. Phase 1 — Ship

### 1.1 Command-line tool (~0.5 day)

**Goal:** `codesentinel scan <path>` works without the API or browser.

1. Add `pyproject.toml` at the repository root: package `backend/app` as
   `codesentinel`, dependencies from `backend/requirements-app.txt`, entry
   point `codesentinel = app.cli:main`. Keep torch an optional extra (`[ml]`).
2. Add `backend/app/cli.py`:
   - `scan PATH` — a file, a directory, or a `.zip`; reuse
     `language_registry.EXTENSION_TO_LANGUAGE` and the same skip rules as
     `api/analyze_repository.py` (vendored folders, size limits).
   - `--format text|json|sarif|markdown` — Markdown reuses
     `report_service.render_markdown`; SARIF 2.1.0 maps each finding to a
     `result` with `ruleId` = CWE, `level` from severity, and a
     `physicalLocation` with file and line.
   - `--fail-on CRITICAL|HIGH|MEDIUM|LOW` — exit code 1 if any finding is at
     or above the level; 0 otherwise; 2 on usage errors.
   - `--ml` — add model scores for C/C++ (off by default; needs torch).
3. Tests in `backend/tests/test_cli.py`: exit codes, each output format,
   SARIF validated against the 2.1.0 schema (vendor the schema file), a
   directory with mixed languages, a ZIP.

**Done when:** `pip install -e .` then `codesentinel scan backend/tests
--format sarif` prints valid SARIF, and the tests pass.

### 1.2 Continuous integration (~2 hours)

**Goal:** every push and pull request runs the test suite.

1. Add `.github/workflows/tests.yml`: Ubuntu and Windows, Python 3.14;
   install `torch` CPU wheel, then `pip install -r backend/requirements.txt`;
   run `python -m pytest backend/tests -q`; install Node for the renderer
   tests.
2. Add a lint job (`ruff check backend`) — fix or baseline existing warnings
   first so the job starts green.
3. Add a status badge to `README.md`.

**Done when:** a pull request shows both jobs green.

### 1.3 Pull-request scanning (~0.5 day)

**Goal:** CodeSentinel comments on code in other repositories' pull requests.

1. `.github/workflows/codesentinel-scan.yml` (example for users): run
   `codesentinel scan . --format sarif > results.sarif`, then
   `github/codeql-action/upload-sarif` so findings appear in the Code
   Scanning tab.
2. `.pre-commit-hooks.yaml` exposing `codesentinel scan --fail-on HIGH` on
   staged files.
3. Document both in the README.

**Done when:** the workflow, run on this repository, uploads SARIF and the
findings appear under Security → Code scanning.

### 1.4 Docker image (~2 hours)

1. `Dockerfile`: Python slim base, `requirements-app.txt` only (no torch by
   default), copy `backend/` and `frontend/`, run uvicorn on 8000 and serve
   the frontend (FastAPI `StaticFiles` mount, or a second stage with nginx).
2. `docker-compose.yml` with a volume for `data/` so the SQLite store and an
   optional checkpoint persist.
3. A build arg `WITH_ML=1` that installs the CPU torch wheel.

**Done when:** `docker compose up` serves the UI at `localhost:8000` and an
analysis round-trips.

### 1.5 Deployment hardening (~0.5 day)

| Item | Where | Change |
|---|---|---|
| Debug off by default | `backend/app/config.py` | `debug: bool = False` |
| Production CORS | `config.py` | document `CORS_ALLOW_ORIGINS`; refuse `*` with credentials |
| Optional API key | new dependency in `app/main.py` | if `API_KEY` is set, require `X-API-Key` on every route except `/health` |
| Rate limiting | middleware | per-IP token bucket on `/analyze*` (e.g. 30/min), configurable |
| Upload limits | already enforced | add tests for limits under the API key path |

**Done when:** tests cover each setting, and the README has a "Deploying"
section listing every environment variable.

### 1.6 Browser end-to-end tests (~0.5 day)

1. Playwright (Python) in `backend/tests/e2e/`, marked so they run only when
   `CODESENTINEL_E2E=1`.
2. Start uvicorn and the static server in a fixture; test: analyze a snippet
   and see findings; upload a file; upload a ZIP; open History, filter,
   delete; download a report.
3. Run them in CI in a separate job.

**Done when:** the e2e job is green in CI.

---

## 4. Phase 2 — Make the findings trustworthy

The CrossVul result is the most important input here. Each step below is
measured with the same evaluator, so progress is a number, not an opinion.

### 2.1 Diff-aware evaluation (~1 day) — DONE 30 Nov

*Done without downloading anything: CrossVul has both versions of every
file, so the changed lines come from a local diff. Results:
`reports/CROSSVUL_EVALUATION.md` §4b.*

**Goal:** score a finding as correct only if it is on a line the fix changed.

1. Fetch the patch for each CrossVul commit (`commits.list` /
   `metadata.json` hold the GitHub URLs). Cache diffs under
   `data/crossvul/diffs/` (rate-limited; use a token; expect some repositories
   to be gone and record them).
2. Extend `backend/ml/evaluation/crossvul_eval.py`: a finding in a `bad` file
   is a **hit** if its line is among the lines the fix removed or changed;
   report line-level precision and recall per language alongside the current
   file-level numbers.
3. Unit tests with synthetic diffs.

**Done when:** `reports/CROSSVUL_EVALUATION.md` has a line-level table.
This is the baseline every change in 2.2–2.3 must improve.

### 2.2 Sanitizer-aware rules (~2 days) — FIRST PASS DONE 30 Nov

*Held-out result: vulnerable line located in 114 pairs (was 69), right CWE
75 (was 32), count discrimination +0.0138 (PHP +0.0451). Target below not
yet met outside PHP. Details: `reports/CROSSVUL_EVALUATION.md` §4c.*

**Goal:** stop reporting code that is already fixed.

1. For each language in `app/services/language_rules.py` and the original
   rule lists in `vulnerability_service.py`, add the sanitizers that the
   common fixes introduce, e.g. PHP `htmlspecialchars`, `intval`,
   `mysqli_real_escape_string`, prepared statements; JS `escapeHtml`,
   `textContent`; Python `shlex.quote`, parameterized `execute`; Ruby
   `sanitize`, `h()`, `where(...: ...)`; C bounded copies with a size check.
2. A rule finding is suppressed when its argument is wrapped in, or was
   assigned from, a sanitizer on the same or a preceding line in the same
   function (use the DFG: follow the variable's DEF to see if it passed
   through a sanitizer).
3. Add each sanitizer as a SAFE sample in `test_language_corpus.py`.

**Done when:** pair-level `net_discrimination` on CrossVul is clearly above
zero for PHP, JavaScript, Python and Ruby (target ≥ 0.05), with no corpus
regressions.

### 2.3 Taint coverage per language (~1–2 days) — FIRST PASS DONE 30 Nov

*Held-out: taint locates the vulnerable line in 20 pairs (was 12), line
precision 6.3× chance (was 3.4×). Cross-file flows (controller → template)
remain out of reach of a single-file engine.*

The taint engine flags 2.5% of CrossVul files. Add framework sources and
sinks where CrossVul's CWE mix is concentrated: PHP (XSS, SQL), JavaScript
(XSS — DOM sinks, Express `res.send`), Ruby on Rails (`params`, `render
html:`), Java servlets/Spring (`@RequestParam`, `getWriter().print`), Go
`net/http` (`w.Write`, `fmt.Fprintf(w, ...)`). Measure after each language.

### 2.4 Model scores in repository scans (~2 hours)

`api/analyze_repository.py` calls `build_response` without
`ml_prediction`. Score C/C++ files with `ml_service.score_code`, with a total
time budget (e.g. 60 s) and `functions_skipped` reported when it runs out.

### 2.5 Kotlin and Swift data

CrossVul has none. Options: search CVEfixes (larger, SQLite, ~50 GB
uncompressed) for `.kt`/`.swift`; or hand-label a small set of real
advisories (GitHub Security Advisories filtered by ecosystem). Until then,
document both as "corpus-tested only".

---

## 5. Phase 3 — Extend the model

### 3.1 Multi-language training data (~3 days) — DONE 30 Nov

*Built from CrossVul by `backend/ml/preprocessing/build_crossvul_functions.py`; split by fix
commit (not project — projects are shared, documented as a concern); leakage-cleaned;
dataset card `reports/MULTILANG_DATASET_CARD.md`.*

1. Build a function-level dataset from CrossVul (and CVEfixes if needed):
   extract functions from `bad`/`good` files with tree-sitter
   (`ml_service.extract_functions` generalised to all languages), label a
   function vulnerable if the fix changed it (needs 2.1's diffs), benign
   otherwise.
2. Run the **same** leakage audit as PrimeVul
   (`backend/ml/preprocessing/audit_splits.py`), split by **project**, not by
   file, so no repository appears in two splits.
3. Write a dataset card like `reports/DATASET_CARD.md`.

### 3.2 Train and evaluate (~1 week, ~12 h GPU per run) — DONE 2 Dec

*Run 1 (class weight 19:1) collapsed to a constant score by epoch 2 and was stopped. Run 2
(undersampled to 10:1) completed six epochs, selected epoch 3, and was evaluated once:
test F1 0.2335, PR-AUC 0.1643.*

1. Start from the PrimeVul checkpoint (continued fine-tuning) and from base
   CodeBERT; compare on validation only.
2. CodeBERT was pretrained on Go, Java, JavaScript, PHP, Python and Ruby —
   expect those to work best; C#, Kotlin, Swift and Rust were not in its
   pretraining.
3. Same protocol as before: select on validation, freeze threshold and
   calibration with `select_threshold.py`, score test **once** with
   `test_model.py`, record it in the ledger.
4. Enable the API for the new languages: `ML_LANGUAGES` in
   `app/services/ml_service.py` and per-language policies.

**Run training on AC power** (`reports/REPRODUCIBILITY.md` §1).

**Follow-up protocol:** the original commit-split test is spent. Remaining
length-bias, chunking/pooling and seed experiments must use the new
project-disjoint split above, select checkpoints and thresholds on validation,
and report the held-out test only after all choices are frozen.

### 3.3 Length bias (~2–3 days incl. GPU)

Retrain with length-stratified sampling (equal positive/negative share per
length decile) or a length feature removed by adversarial debiasing; target:
non-zero recall in deciles D1–D4 without losing more than ~5% PR-AUC.

**Candidate prepared:** use
`undersample_chunked.py --ratio 10 --length-boundaries 360` on chunk records
that include `char_length`. The short and long strata each retain their
positives and sample negatives separately. This does not count as complete
until validation confirms recall below 360 improves without an unacceptable
PR-AUC loss, followed by the frozen project-held-out evaluation.

### 3.4 Confidence intervals (~12 h GPU per seed)

Repeat the final training with seeds 43 and 44; report mean ± std of test
metrics. Needs a fresh test-evaluation protocol entry, because the PrimeVul
test budget is spent.

---

## 6. Phase 4 — Research (optional)

Only if the original architectural claim (security-aware graph + GATv2) is
still the goal. `reports/RESEARCH_CONTRIBUTION.md` §3–4 explains why these
were descoped.

| Item | What it takes | Estimate |
|---|---|---|
| GATv2 over the CPG | install `torch_geometric`; export CPGs as graph tensors for 174k functions; node features from CodeBERT token embeddings; train; ablate graph vs no graph | 2–4 weeks |
| GraphCodeBERT | produce token-aligned data-flow edges per chunk (the DFG exists; alignment to BPE tokens does not); re-chunk; retrain | 1–2 weeks |
| Explainability | attribution (integrated gradients) mapped from tokens back to lines; show the top lines in the results page | ~1 week |

---

## 7. Phase 5 — Close-out

1. **Docs:** after each phase, update `README.md`, `PROJECT_STATUS.md`,
   `reports/COMPLETION_AUDIT.md`, `reports/PROGRESS_REPORT.md`.
2. **Second-machine reproduction:** follow `reports/REPRODUCIBILITY.md` on a
   clean machine; record any step that differs.
3. **Paper (if wanted):** the defensible contribution is empirical —
   leakage audit of PrimeVul, frozen-threshold protocol, the length-bias
   finding, and the CrossVul result that line-pattern detectors are at chance
   on before/after pairs.
4. **Repository hygiene:** delete the merged remote branch
   `ml/codebert-vulnerability-classifier`; tag a release (`v1.0.0`) once
   Phase 1 is done.

---

## 8. Definition of done

The project is complete when every box is ticked:

- [x] `codesentinel scan` installs with pip and prints SARIF *(30 Nov; verified in CI)*
- [x] CI runs the full test suite on every pull request, green *(30 Nov: Ubuntu + Windows + Docker + lint)*
- [x] PR-scanning workflow uploads to GitHub Code Scanning *(30 Nov; action.yml + pre-commit hook)*
- [x] `docker compose up` serves the app *(30 Nov; verified in CI)*
- [x] Debug off, API key and rate limit available, documented *(30 Nov)*
- [x] Browser e2e tests pass in CI *(30 Nov; 10 Playwright tests)*
- [x] Line-level CrossVul evaluation exists *(30 Nov; diffs computed locally — located 3.4% of pairs, 7.3x chance line precision)*
- [ ] Detector net discrimination ≥ 0.05 in PHP, JS, Python, Ruby *(prior held-out split scored; fresh project-disjoint evaluation required)*
- [x] Model scores in repository scans *(30 Nov; time-budgeted)*
- [x] Model trained and tested once for Go, Java, JavaScript, PHP, Python,
      Ruby, with a dataset card and a ledger entry *(2 Dec; commit-based split)*
- [x] Fresh project-disjoint multi-language follow-up split created and
      leakage-audited *(2 Dec; held-out test remains unused)*
- [ ] Length bias reduced (non-zero recall below 360 characters)
- [ ] Results with ≥ 3 seeds
- [ ] Final documentation updated; release v1.0.0 already tagged *(30 Nov)*
- [ ] Reproduced on a second machine *(requires access to another host)*
- [ ] (optional) GATv2 / GraphCodeBERT / explainability

---

## 9. Ground rules that keep the results honest

These are already enforced in code; keep them:

- The test split of any dataset is scored **once**, after threshold and
  calibration are frozen on validation (`artifacts/test_evaluations.jsonl`).
- Threshold and calibration are re-derived whenever the checkpoint changes;
  the API refuses a policy older than its checkpoint.
- No sample or placeholder data in the frontend; rendering uses `textContent`.
- Every number in a report is copied from command output; nothing is
  estimated in a results table.
- Commit each step separately, as `manishreddy1767`, with tests passing.
