# Dataset card — multi-language functions from CrossVul

**Built:** 30 Nov 2026 · **Builder:** `backend/ml/preprocessing/build_crossvul_functions.py`
(commit `132fa8d`) · **Status:** used for the Phase 3 multi-language model

## Source

CrossVul v2.0 (Nikitopoulos et al., 2021), Zenodo record 4734050, CC-BY-4.0,
MD5 `aa95465e9dc98ce222ab2f3aa7af5997` (verified). Every file changed by a CVE
fix commit, before and after the fix, grouped by CWE and language.

## Construction

| Step | What |
|---|---|
| Languages | PHP, JavaScript, Python, Java, Ruby, Go — the six CodeBERT was pretrained on. Kotlin and Swift are absent from CrossVul; C/C++ have the PrimeVul model. |
| Functions | named functions and methods, extracted with the analyzer's tree-sitter grammars; at least 2 lines; files over 1 MB skipped |
| Label 1 | a function in the pre-fix file that overlaps a line the fix changed (local diff of the two versions) |
| Label 0 | every function in the post-fix file — the fixed versions and all unchanged functions (recorded once) |
| Duplicates | exact duplicates kept once (21,397 dropped); texts seen with both labels dropped (1,322) |
| Split | by fix commit: crc32(commit) % 4 → 0 test, 1 valid, 2–3 train. The test commits are the same held-out commits used for the rule evaluation |
| Leakage cleaning | `audit_splits` + `clean_split_duplicates`: 165 train records (0.47%) removed for normalized-code matches with valid/test |

## Size after cleaning

| Split | Language | Vulnerable | Benign |
|---|---|---|---|
| train | PHP | 669 | 11,982 |
| train | Java | 273 | 6,097 |
| train | Python | 330 | 7,338 |
| train | Ruby | 197 | 3,315 |
| train | JavaScript | 152 | 2,927 |
| train | Go | 121 | 1,550 |
| **train** | **all** | **1,741** | **33,045** |
| valid | all | 821 | 12,951 |
| test | all | 842 | 13,316 |

(Per-language train counts are before the 165-record cleaning; totals after.)
Class ratio about 19:1; the trainer's `pos_weight` is 18.98. Chunking:
50,574 train chunks, 504 train functions truncated at 8 chunks.

## Training notes

- **Run 1** trained on all 34,786 training functions with the raw class weight
  (`pos_weight` 18.98). Validation PR-AUC 0.0708 after epoch 1, then 0.0597
  with ROC-AUC 0.5004 after epoch 2 — every function scored alike, training
  loss flat. Stopped; log kept as
  `artifacts/logs/multilang_train_run1_pw19_collapsed.log`.
- **Run 2** uses the PrimeVul recipe: all 1,741 vulnerable functions, benign
  undersampled to 10:1 (19,151 functions, `pos_weight` 10.0;
  `undersample_chunked --ratio 10`). Validation and test keep the real 19:1
  balance. It completed six epochs with zero crashes. Epoch 3 was selected:
  validation PR-AUC 0.1479 (chance 0.0596), validation ROC-AUC 0.7435,
  tuned validation F1 0.2273.

## Final test result

The test split was read once after validation-only threshold and calibration
selection.

| Language | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Go | 0.2241 | 0.5000 | 0.3095 | 0.1871 | 0.7598 |
| Java | 0.1818 | 0.3383 | 0.2365 | 0.1657 | 0.6905 |
| JavaScript | 0.1915 | 0.1098 | 0.1395 | 0.1719 | 0.7897 |
| PHP | 0.1859 | 0.3498 | 0.2427 | 0.1977 | 0.7408 |
| Python | 0.1388 | 0.3697 | 0.2018 | 0.1079 | 0.7439 |
| Ruby | 0.2128 | 0.3077 | 0.2516 | 0.1652 | 0.6876 |
| **All** | **0.1799** | **0.3325** | **0.2335** | **0.1643** | **0.7354** |

## Leakage audit after cleaning

| Pair | Exact code | Normalized code | Hash / idx / commit | Project |
|---|---|---|---|---|
| train ↔ valid | clean | clean | clean | shared (concern) |
| train ↔ test | clean | clean | clean | shared (concern) |
| valid ↔ test | clean | **73 test records** (0 label conflicts) | clean | shared (concern) |

The residual valid ↔ test overlap is kept, as for PrimeVul: removing it would
change the held-out test set. Projects are shared across splits (the split is
by commit), so held-out results partly measure within-project generalisation.

## Known weaknesses

1. **Label noise.** A function touched by a security fix is not necessarily
   the vulnerable one (refactors, version bumps, tests in the same commit).
   Functions are labelled from the diff, not by a human.
2. **Small.** 1,741 vulnerable training functions over six languages, against
   5,550 in one language for PrimeVul. Go and JavaScript have under 200 each.
3. **Benign means "after the fix".** Benign examples come from the same files
   as the vulnerable ones; the model is not shown code from unrelated
   projects.
4. **Paired near-duplicates.** The fixed version of a vulnerable function is
   a near-copy with the opposite label, in the same split. This is
   intentional (it teaches the difference) but makes the task hard.

## Project-disjoint follow-up split

Built 2 Dec 2026 with
`backend.ml.preprocessing.project_disjoint_split`. This is a separate
evaluation protocol; it does not change or replace the commit-based split used
for the model results above.

All records from the existing cleaned splits were regrouped by repository.
Projects were assigned once to train/validation/test (70/15/15), with a
deterministic language/label-aware assignment. Conflicting normalized-code
labels were discarded, and repeated normalized code was retained in only one
split. The strict leakage audit found no cross-split code, identity, commit or
project overlap.

| Split | Projects | Functions | Vulnerable | Benign |
|---|---:|---:|---:|---:|
| Train | 574 | 43,306 | 2,273 | 41,033 |
| Validation | 129 | 9,383 | 509 | 8,874 |
| Test | 125 | 9,396 | 501 | 8,895 |

After chunking, train/validation/test contain 63,207 / 14,071 / 13,562 chunks.
The training-only 10:1 file contains 25,003 functions. The new test split has
not been scored and is reserved for preregistered follow-up experiments.
Generated files and audit JSON are git-ignored; the deterministic builder and
its unit tests are tracked.

### Length-stratified training candidate

The project-held-out training data has 571 vulnerable / 20,822 benign
functions below 360 characters and 1,702 vulnerable / 20,211 benign
functions at or above 360 characters. New chunked records carry `char_length`,
and `undersample_chunked` can enforce the same 10:1 negative ratio separately
in both bins. This retains all 2,273 positives and samples 5,710 short plus
17,020 long negatives. No model result from this sampling strategy is available
yet; the baseline and candidate are to be compared on validation only before
the held-out test is opened.

### Project-disjoint baseline

Seed 42 completed six epochs on the globally undersampled training file with
zero crashes. Validation selected epoch 3 (PR-AUC 0.1480; always-positive
baseline 0.0542; F1-tuned threshold 0.05). The six epoch validation PR-AUCs
were 0.1349, 0.1439, 0.1480, 0.1215, 0.1311 and 0.1301. Use this as the
validation-only reference for the length-stratified candidate. Do not score
the reserved project-disjoint test until the experiment choices are frozen.

On validation, the baseline checkpoint's threshold was 0.05. Recall was 1/108
(0.0093) and PR-AUC 0.0556 for functions under 360 characters, versus 53/401
(0.1322) and PR-AUC 0.1715 for functions at least 360 characters. These are
validation-only diagnostics and establish the baseline for the candidate; they
are not held-out test results.

The seed-42 length-stratified candidate completed six epochs without crashes;
epoch 3 was selected with overall validation PR-AUC 0.1179 (baseline 0.1480).
At threshold 0.05, recall changed to 15/108 (0.1389) for `<360` and 59/401
(0.1471) for `>=360`; per-bin PR-AUC was 0.0535 and 0.1623 respectively. The
short-function recall improved, but the 20.4% overall PR-AUC loss exceeds the
5% allowance. This candidate fails the validation acceptance target. The
held-out test remains unused.

## Reproduce

```bash
python -m backend.ml.preprocessing.build_crossvul_functions
python -m backend.ml.preprocessing.audit_splits --dir data/multilang/processed --json artifacts/reports/multilang/leakage_raw.json
python -m backend.ml.preprocessing.clean_split_duplicates --in-dir data/multilang/processed --out-dir data/multilang/processed_clean --dimensions exact_code normalized_code hash idx commit_id
python -m backend.ml.preprocessing.chunk_dataset --in-dir data/multilang/processed_clean --out-dir data/multilang/chunked

# Independent project-held-out evaluation protocol (does not overwrite the
# commit-based dataset or its test result).
python -m backend.ml.preprocessing.project_disjoint_split
python -m backend.ml.preprocessing.audit_splits --dir data/multilang/project_split/processed --strict --json artifacts/reports/multilang/project_split_leakage.json
python -m backend.ml.preprocessing.chunk_dataset --in-dir data/multilang/project_split/processed --out-dir data/multilang/project_split/chunked_length
python -m backend.ml.preprocessing.undersample_chunked --input data/multilang/project_split/chunked_length/primevul_train_chunked.jsonl --output data/multilang/project_split/chunked_length/primevul_train_chunked_length10.jsonl --ratio 10 --seed 42 --length-boundaries 360
```
