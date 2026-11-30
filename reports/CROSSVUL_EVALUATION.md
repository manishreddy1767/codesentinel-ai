# Real-data evaluation of the rule and taint detectors — CrossVul

**Date:** 30 Nov 2026 · **Commit:** `ddb49d6` · **Status:** MEASURED

> Every number here comes from `artifacts/reports/crossvul_eval.json` and
> `artifacts/logs/crossvul_eval.log`, produced by
> `python -m backend.ml.evaluation.crossvul_eval`.

## 1. What was measured

**Dataset:** CrossVul v2.0 (Nikitopoulos et al., 2021), Zenodo record
4734050, licence CC-BY-4.0, MD5 `aa95465e9dc98ce222ab2f3aa7af5997`
(verified). It holds every source file changed by a CVE fix commit: the
version **before** the fix (labelled vulnerable) and **after** it (labelled
fixed), grouped by CWE and language.

**Scope:** 9,923 before/after pairs (19,846 files) in the 11 analyzer languages
CrossVul contains. 2 pairs were skipped for exceeding the API's 1 MB limit.
0 analyzer errors. Runtime 405 s on CPU.

**Not measurable:** Kotlin and Swift have **no files** in CrossVul.

**Detectors:** `rules`, `taint` and `rules_taint` (the two combined), the same
functions the API uses, called with the file's language.

## 2. Results

File level: every file is a sample, "any finding" is the alarm. Half the files
are vulnerable, so **chance precision is 0.50 and chance PR-AUC is 0.50**.
Pair level: does the detector flag only the vulnerable version (*bad>good*),
only the fixed one (*good>bad*), and does the fix remove a finding with the
pair's own CWE (*fix CWE*)?

| Language | Pairs | Precision | Recall | F1 | PR-AUC | bad>good | good>bad | fix CWE |
|---|---|---|---|---|---|---|---|---|
| C | 4,408 | 0.493 | 0.320 | 0.388 | 0.498 | 6 | 45 | 0 |
| PHP | 2,249 | 0.495 | 0.552 | 0.522 | 0.497 | 15 | 39 | 20 |
| JavaScript | 740 | 0.503 | 0.443 | 0.471 | 0.501 | 15 | 11 | 7 |
| Java | 604 | 0.493 | 0.164 | 0.246 | 0.498 | 3 | 6 | 2 |
| Python | 577 | 0.512 | 0.345 | 0.412 | 0.505 | 16 | 7 | 4 |
| Ruby | 489 | 0.504 | 0.438 | 0.468 | 0.500 | 9 | 6 | 3 |
| C++ | 484 | 0.479 | 0.256 | 0.334 | 0.495 | 0 | 11 | 0 |
| Go | 194 | 0.500 | 0.284 | 0.362 | 0.502 | 3 | 3 | 0 |
| C# | 107 | 0.458 | 0.206 | 0.284 | 0.498 | 1 | 5 | 0 |
| TypeScript | 52 | 0.500 | 0.135 | 0.212 | 0.506 | 0 | 0 | 0 |
| Rust | 19 | 0.500 | 0.421 | 0.457 | 0.500 | 0 | 0 | 0 |
| **All** | **9,923** | **0.496** | **0.374** | **0.426** | **0.499** | **68** | **133** | **36** |

(`rules_taint` shown; `rules` alone is within 0.01 everywhere. `taint` alone
flags 2.5% of files, precision 0.507.)

## 3. What this means

**The detectors do not tell a vulnerable file from its fixed version.**
Precision and PR-AUC sit at chance in every language. Across all pairs the
detectors flag the fixed version alone *more* often (133) than the vulnerable
version alone (68), and a fix removes a finding of its own CWE in **36 of
9,923 pairs (0.36%)**.

This is not the same as "they find nothing". Recall reaches 0.55 in PHP and
0.44 in JavaScript and Ruby: the rules fire on dangerous APIs (`echo $_GET`,
`innerHTML`, `system`, SQL strings) in a large share of these files. But the
same APIs are still there after the fix, because a fix usually changes one
line — adds an escape call, a bounds check, a parameter — and leaves the
surrounding risky code in place. A whole-file, line-pattern detector cannot
see that difference.

Where it can, it sometimes does: in PHP, 303 vulnerable files carry a finding
of the right CWE (mostly XSS and SQL injection), and in 20 of those the fix
removed it.

**Compared with PrimeVul** (C/C++, function level): there the rules reached
PR-AUC 0.0378 against a 0.0268 chance rate — 1.41× chance. That measured
whether risky APIs occur more in vulnerable *functions* than in unrelated
benign ones, which is a weaker test. CrossVul's paired design asks the harder
question, and the answer is no better than chance.

## 4. Caveats

1. **Label noise.** Every file touched by a security commit is labelled
   vulnerable, even when the vulnerability is in another file of the same
   commit; and a "fixed" file can still contain other weaknesses.
2. **Whole files.** Pairs are near-identical files; a detector that is not
   aware of the changed lines is structurally limited to about chance here.
3. **Small samples:** TypeScript (52), Rust (19) and C# (107) are too small
   for firm per-language conclusions.
4. `.h` headers were analysed as C.

## 5. What would improve it

- **Diff-aware scoring:** report whether a finding lies on a line the fix
  changed. That needs the commit diffs (CrossVul's `commits.list` links them)
  and is the honest way to score a line-level detector on this data.
- **Sanitizer awareness in rules:** most XSS/SQL fixes add `htmlspecialchars`,
  `escape`, a prepared statement or a validation check. Rules that suppress a
  finding when the value is sanitized on the same line would start to
  separate the pairs; the taint engine already models sanitizers, but has
  few sources and sinks per language.
- **A learned model per language** (progress report §5.2): the PrimeVul model
  separates vulnerable from benign functions at 6.1× chance; the same
  approach on CrossVul/CVEfixes data is the most promising route.

## 6. Reproduce

```bash
# data: https://zenodo.org/records/4734050 -> data/crossvul/raw/dataset.zip
python -m backend.ml.evaluation.crossvul_eval
```
