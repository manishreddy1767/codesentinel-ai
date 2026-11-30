# Final Evaluation — CodeSentinel-AI

**Last updated:** 29 Nov 2026
**Status:** COMPLETE — training finished, policy frozen on validation, test split
scored **once**

Label key: **MEASURED** (from command output) · **NOT IMPLEMENTED**

> Every number in this document was copied from command output (logs under
> `artifacts/logs/`, reports under `artifacts/reports/`). Nothing is estimated.

---

## 1. Headline

On the PrimeVul **test** split (25,911 functions, 695 vulnerable, 2.68%), at
the threshold frozen on validation:

| | Precision | Recall | **F1** | **PR-AUC** | MCC | ROC-AUC |
|---|---|---|---|---|---|---|
| **CodeBERT (this project)** | 0.1739 | 0.3540 | **0.2332** | **0.1632** | 0.2187 | 0.8348 |
| rules_only baseline | 0.1132 | 0.0432 | 0.0625 | 0.0305 | — | — |
| taint_only baseline | 0.0000 | 0.0000 | 0.0000 | 0.0268 | — | — |
| always-positive | 0.0268 | 1.0000 | 0.0522 | 0.0268 | 0 | 0.5 |
| CodeBERT, PrimeVul paper (Ding et al., Table V) | — | — | 0.2086 | — | — | — |

- The model's F1 is **more than 3× the rules engine's** (0.2332 vs 0.0625) and
  its PR-AUC is **6.09× chance** against the rules engine's 1.14×
  (rules re-measured after two rule false positives fixed on 30 Nov (the SQL rule matched keyword substrings such as `update(` and `from`; the Python `eval`/`exec` rule matched method calls like `model.eval()`); see §5).
- It is **+2.5 F1 points above the published CodeBERT result** on the same
  benchmark (20.86), and above every model in the paper's table, including
  7B-parameter decoders (§6). The protocols are not identical (§6), so this is
  "at or slightly above the published level", not a new state of the art.
- Operationally, on 25,911 functions: **246 of 695 vulnerabilities found, 449
  missed, 1,169 false alarms.** A reviewer working the alerts sees a true
  vulnerability **17.4%** of the time — about one alert in six.

The one-shot ledger `artifacts/test_evaluations.jsonl` has **exactly one
entry** (29 Nov 2026 18:15 UTC, checkpoint sha256 prefix `0ebdf922d637a3bc`).
Every analysis after it (§5, §7–§9) reads the saved predictions.

---

## 2. Model and training run

| Field | Value |
|---|---|
| Architecture | `HierarchicalCodeBERTClassifier` over `microsoft/codebert-base` (124.6 M parameters) |
| Chunking | ≤510 body tokens, 128 overlap, BOS/EOS per chunk, ≤8 chunks per function |
| Pooling | chunk `cls` → function `mean` (scatter by `function_index`) |
| Head | dropout 0.48 → `Linear(768, 1)` → raw logit |
| Loss | `BCEWithLogitsLoss(pos_weight=10.0)` — the measured train imbalance is 30.43:1; 10.0 is the configured weight on the 10:1 undersampled set |
| Optimiser | AdamW, lr 1.827e-05, weight decay 0.0732, warmup 9%, linear decay over 6 epochs (45,792 steps) |
| Training data | 61,050 functions (all 5,550 positives; negatives undersampled 10:1) |
| Validation data | 25,430 functions at the true ratio (699 positives) |
| Selection | best **validation PR-AUC**; patience 6, so all 6 epochs ran |
| Hardware | 1× RTX 3050 Laptop, 4 GB, on AC power |
| Reliability | **1 attempt, 0 crashes**; resumed once from the batch-3,750 checkpoint of epoch 1 when patience was raised from 2 to 6 (verified 26/26 before resuming) |
| Selected checkpoint | **epoch 5**, step 38,160 — 16/16 integrity checks in a fresh process |

### Epoch trend — validation only

| Epoch | PR-AUC | F1 (tuned) | Precision | Recall | ROC-AUC | Brier | Tuned threshold | Train loss |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.1315 | 0.2214 | 0.1583 | 0.3677 | 0.8070 | 0.0329 | 0.27 | 1.8113* |
| 2 | 0.1490 | 0.2430 | 0.1903 | 0.3362 | 0.8049 | 0.0314 | 0.17 | 1.6719 |
| 3 | 0.1642 | 0.2439 | 0.1942 | 0.3276 | 0.8331 | 0.0444 | 0.48 | 1.5823 |
| 4 | 0.1768 | **0.2672** | 0.1981 | 0.4106 | 0.8302 | 0.0365 | 0.12 | 1.5042 |
| **5** | **0.1801** | 0.2604 | 0.1968 | 0.3848 | 0.8341 | 0.0364 | 0.09 | 1.4248 |
| 6 | 0.1732 | 0.2570 | 0.2238 | 0.3019 | 0.8352 | 0.0426 | 0.54 | 1.3278 |

\* epoch-1 loss averages only the 3,881 batches run after the resume.

PR-AUC rose every epoch through 5 (+37% from epoch 1) and fell at epoch 6 while
training loss kept falling — the first sign of overfitting, so the six-epoch
budget was about right. Epoch 4 had the best tuned F1, but the selection metric
was fixed in advance as PR-AUC and was not changed after seeing the numbers.

The earlier 3-epoch run (Sep 2026) reached 0.1450 at epoch 3; this run reached
0.1642 at the same point. Part of that is the longer LR schedule (less decay by
epoch 3); runs are not bit-reproducible (`REPRODUCIBILITY.md` §1).

---

## 3. Frozen decision policy — validation only

`data/checkpoints/decision_policy.json`, written by `select_threshold.py` on
the final checkpoint **before** the test split was read.

### Threshold objectives (raw scores, validation)

| Objective | Threshold | Precision | Recall | F1 | FP | FN |
|---|---|---|---|---|---|---|
| **f1** (selected) | 0.090 | 0.1968 | 0.3848 | **0.2604** | 1,098 | 430 |
| fbeta (β=2) | 0.050 | 0.1806 | 0.4263 | 0.2537 | 1,352 | 401 |
| mcc | 0.060 | 0.1880 | 0.4106 | 0.2579 | 1,240 | 412 |
| recall_at_precision(0.5) | 0.950 | 0.3356 | 0.1402 | 0.1978 | 194 | 601 |
| *default 0.5* | 0.500 | 0.2433 | 0.2589 | 0.2509 | 563 | 518 |

`recall_at_precision(0.5)` could not meet its constraint: **no threshold gives
50% precision**; the best found was 0.3356.

### Calibration

| Method | Out-of-fold ECE | Brier | PR-AUC | Verdict |
|---|---|---|---|---|
| uncalibrated | 0.02984 | 0.036363 | 0.1801 | — |
| **Platt** | 0.00942 | 0.024785 | 0.1801 | **ADOPTED** (−68.4% ECE, 21.1× noise floor) |
| isotonic | 0.00117 | 0.024533 | 0.1691 | **REJECTED** — PR-AUC −6.1% (bar 2%) |

Isotonic had the lower ECE, but its step function tied distinct scores and cost
6.1% PR-AUC, so the ranking guard rejected it. Uncalibrated, the top decile of
scores claimed 32.5% and delivered 13.9%.

**Frozen:** Platt (coefficient 0.3498, intercept −1.9397), threshold **0.0600**
re-derived on the calibrated scale (= raw 0.0895). Validation at that point:
P 0.1966 · R 0.3848 · F1 0.2603.

---

## 4. Test split — MEASURED, once

| Metric | @ frozen threshold 0.060 | @ default 0.5 |
|---|---|---|
| Precision | **0.1739** | 0.3390 |
| Recall | **0.3540** | 0.0576 |
| F1 | **0.2332** | 0.0984 |
| MCC | 0.2187 | 0.1307 |
| PR-AUC | **0.1632** (chance 0.0268) | same |
| ROC-AUC | 0.8348 | same |
| Brier (calibrated) | 0.0246 | same |
| Accuracy | 0.9376 | 0.9717 |
| TP / FP / FN / TN | 246 / 1,169 / 449 / 24,047 | 40 / 78 / 655 / 25,138 |

- **Validation → test drop is small:** F1 0.2603 → 0.2332, PR-AUC 0.1801 →
  0.1632. The test distribution differs from validation (CWE mix, projects), so
  some loss was expected; nothing here suggests the threshold was overfitted.
- **0.5 would have been the wrong threshold:** F1 0.0984. Choosing the
  threshold on validation more than doubles F1 on test.
- **Accuracy is the least informative number:** the 0.5 setting scores higher
  accuracy (0.9717) while finding 40 vulnerabilities instead of 246.
- **Calibration held up on unseen data:** test ECE 0.0092 and MCE 0.0217 (the
  frozen Platt map was never fitted on test).

---

## 5. Comparison and hybrids — test, from saved predictions

| Variant | Precision | Recall | F1 | PR-AUC | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| **ml_only** | 0.1739 | 0.3540 | **0.2332** | **0.1632** | 246 | 1,169 | 449 |
| rules_only | 0.1132 | 0.0432 | 0.0625 | 0.0305 | 30 | 235 | 665 |
| ml OR rules | 0.1587 | **0.3683** | 0.2218 | — | 256 | 1,357 | 439 |
| ml AND rules | **0.2985** | 0.0288 | 0.0525 | — | 20 | 47 | 675 |
| ml + rules (score) | 0.1587 | 0.3683 | 0.2218 | 0.1612 | 256 | 1,357 | 439 |
| taint_only | 0.0000 | 0.0000 | 0.0000 | 0.0268 | 0 | 4 | 695 |
| ml OR taint | 0.1734 | 0.3540 | 0.2327 | — | 246 | 1,173 | 449 |
| rules_taint | 0.1128 | 0.0432 | 0.0624 | 0.0305 | 30 | 236 | 665 |

(PR-AUC for OR/AND rows is over a 0/1 score and is not a ranking measure.)

- **No hybrid beats the model alone on F1.** OR-ing in the rules finds 10 more
  vulnerabilities at the cost of 188 more false alarms.
- **Agreement is the most precise signal available:** when both the model and
  the rules flag a function, it is vulnerable 29.9% of the time (20 of 67),
  against 16.8% for model-only and 5.1% for rules-only alerts. That is a useful
  triage order, not a better detector — it covers only 2.9% of the
  vulnerabilities.
- **Taint adds nothing on PrimeVul:** 4 flags, 0 true positives (§10).
- **Calibration ablation:** raw and calibrated scores give identical PR-AUC,
  ROC-AUC and confusion counts (Platt is monotone); Brier improves 0.0360 →
  0.0246. Calibration buys probability quality, not detection.

**Revision, 30 Nov:** baselines re-measured at commit `5bf1dc2` after two rule false positives fixed on 30 Nov (the SQL rule matched keyword substrings such as `update(` and `from`; the Python `eval`/`exec` rule matched method calls like `model.eval()`).
`rules_only` fell from F1 0.1065 / PR-AUC 0.0378 (1.41× chance) to F1 0.0625 /
PR-AUC 0.0305 (1.14× chance). The faulty SQL rule fired more often in long
functions, which are more often vulnerable — so part of the earlier rules
"signal" was the same length effect the model shows (§7), not detection.
The model's numbers are unchanged: the hybrids above are recomputed from the
saved predictions, and the test split was not scored again (ledger: 1 entry).
All three baselines ran with 0 analyzer errors.

---

## 6. Literature reference point

**Source:** Ding et al., *"Vulnerability Detection with Code Language Models:
How Far Are We?"* (PrimeVul), arXiv:2403.18624, Table V (fine-tuned and
evaluated on PrimeVul).

| Model | Params | F1 |
|---|---|---|
| CodeT5 | 60M | 19.70 |
| CodeBERT | 125M | 20.86 |
| UniXcoder | 125M | 21.43 |
| StarCoder2 | 7B | 18.05 |
| CodeGen2.5 | 7B | 19.61 |
| **This project, CodeBERT** | **125M** | **23.32** |

The whole field sits at F1 18–21 on PrimeVul; the same CodeBERT reaches 62.88
on the leakier BigVul. F1 well above ~0.25 on PrimeVul would be a reason to
check for leakage before celebrating.

| Setting | Paper | This project |
|---|---|---|
| Learning rate | 2e-5 | 1.827e-05 (tuned on validation) |
| Epochs | 10 | 6 (best at 5) |
| Training data | full PrimeVul train | 61,050 undersampled 10:1, leakage-cleaned |
| Threshold | not reported as tuned | tuned on validation, frozen |
| Hardware | A100 80 GB | RTX 3050 Laptop 4 GB |

The validation-tuned threshold is a likely part of the gap: at 0.5 this model
scores F1 0.0984 on test.

---

## 7. Error analysis — test, from saved predictions

`artifacts/reports/error_analysis_test.json`

### The model is strongly length-biased

| Function length (chars, decile) | Positives | Recall | Precision |
|---|---|---|---|
| D1–D4 (16–360) | 46 | **0.0000** | — |
| D5–D7 (360–949) | 119 | 0.084 | 0.139 |
| D8 (949–1,461) | 84 | 0.2024 | 0.1753 |
| D9 (1,461–2,693) | 121 | 0.2810 | 0.0971 |
| D10 (2,693+) | 325 | **0.5692** | 0.2074 |

By chunk count, recall rises from 0.080 for 1-chunk functions to 0.645 for
functions at the 8-chunk cap. **Truncated functions have higher recall (0.648)
than untruncated ones (0.276)** — the opposite of what the truncation concern
predicted. Vulnerable functions are much longer on average, and the model has
learned that association: it is partly a "long and complex" detector. In
practice, **short vulnerable functions are almost never flagged** — the live API
check scores a 14-line function with `strcpy`, `sprintf(buf, input)` and an
off-by-one loop at 0.046, below the 0.060 threshold (though 3.3× the score of a
trivial `add`).

This is the most important limitation for anyone using the model's score.

### By project

Recall varies widely: **tensorflow 0.692** (63 of 91), php-src 0.500, gpac
0.273, vim 0.230, **linux 0.056** (5 of 90). The largest test project is the
one the model does worst on.

### By CWE

Only 11.8% of records carry a CWE, and no CWE has 20 positives on test, so
per-CWE rates are too noisy to report as findings.

### Score separation

Vulnerable: median 0.0351, p90 0.3999. Benign: median 0.0145, p90 0.0325. The
distributions overlap heavily below ~0.04, which is where most short vulnerable
functions sit.

---

## 8. Sensitivity — residual validation↔test overlap

14 test records (0.054%) also appear in validation; **all 14 are benign**.
Excluding them leaves precision, recall, F1, PR-AUC, ROC-AUC and MCC unchanged
to four decimals; only Brier moves, 0.0246 → 0.0247. The overlap does not
affect the result.

---

## 9. Model in the application

The frozen checkpoint and policy are served by the API (`ml_service.py`): C/C++
functions in `/analyze` and `/analyze/file` get a per-function score, shown in
the results page and the Markdown report. Measured on CPU: first request 11.5 s
(model load), then 0.27 s for a two-function file. The score is **additive** —
it never changes the rule-based security score or creates findings — because
of the operating characteristics above (17% precision, length bias).

---

## 10. Why taint finds nothing on PrimeVul

The taint engine's sources, sinks and sanitizers target injection
(`os.system`, `eval`, SQL, `subprocess`), while PrimeVul is overwhelmingly C/C++
memory-safety code. This is a **coverage mismatch between the rule set and the
dataset**, not evidence that taint analysis is useless; the per-language corpus
(`test_language_corpus.py`) shows it working on the classes it targets.

---

## 11. Limitations

1. **Length bias** (§7): recall 0 on functions under 360 characters.
2. **Low precision**: no threshold reaches 50% precision; at the operating
   point about 5 in 6 alerts are false.
3. **Project and CWE shift**: train is dominated by CWE-119/20/264 in
   linux/Chrome/qemu; test by CWE-617 in vim/gpac/tensorflow. 149 projects are
   shared between train and test, so results partly measure within-project
   generalisation.
4. **Undersampling at 10:1** shifts raw probabilities; corrected by the frozen
   Platt calibrator (test ECE 0.0092).
5. **Small tuning budget**: 4 trials × 1 epoch on a 9,000-function subsample.
6. **One run, one seed**: no confidence interval across seeds; runs are not
   bit-reproducible.
7. **C/C++ only**: the model says nothing about Python, Java or JavaScript, and
   the API does not score them.

---

## 12. Not implemented

- **GATv2** — `backend/ml/graphs/` is an empty package; `torch_geometric` is
  not installed.
- **GraphCodeBERT** — needs token-aligned data-flow inputs this pipeline does
  not produce.
- **Model explainability** — no attribution or attention analysis; the score
  says *which function*, not *which line*.

No result in this document may be attributed to any of these.

---

## 13. Reproduce

Exact commands: `reports/REPRODUCIBILITY.md` §5. Logs from this run:
`artifacts/logs/final_train6_full.log`, `select_threshold_final.log`,
`test_model_final.log`, `baselines_final.log`, `compare_final.log`,
`error_analysis_final.log`, `sensitivity_final.log`.
