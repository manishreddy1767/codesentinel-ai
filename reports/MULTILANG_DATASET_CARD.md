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
  balance. Epoch 1: validation PR-AUC 0.1310 (chance 0.0596), ROC-AUC 0.716.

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

## Reproduce

```bash
python -m backend.ml.preprocessing.build_crossvul_functions
python -m backend.ml.preprocessing.audit_splits --dir data/multilang/processed --json artifacts/reports/multilang/leakage_raw.json
python -m backend.ml.preprocessing.clean_split_duplicates --in-dir data/multilang/processed --out-dir data/multilang/processed_clean --dimensions exact_code normalized_code hash idx commit_id
python -m backend.ml.preprocessing.chunk_dataset --in-dir data/multilang/processed_clean --out-dir data/multilang/chunked
```
