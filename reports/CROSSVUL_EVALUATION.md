# Real-data evaluation of the rule and taint detectors — CrossVul

**Date:** 30 Nov 2026 · **Commit:** `5bf1dc2` (re-measured; first run `ddb49d6`) · **Status:** MEASURED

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
| C | 4,408 | 0.493 | 0.200 | 0.284 | 0.498 | 6 | 31 | 0 |
| PHP | 2,249 | 0.498 | 0.437 | 0.466 | 0.500 | 24 | 31 | 20 |
| JavaScript | 740 | 0.510 | 0.201 | 0.289 | 0.502 | 13 | 7 | 7 |
| Java | 604 | 0.500 | 0.028 | 0.053 | 0.500 | 2 | 2 | 2 |
| Python | 577 | 0.551 | 0.151 | 0.237 | 0.510 | 17 | 1 | 4 |
| Ruby | 489 | 0.508 | 0.256 | 0.340 | 0.502 | 6 | 2 | 1 |
| C++ | 484 | 0.489 | 0.140 | 0.218 | 0.498 | 0 | 3 | 0 |
| Go | 194 | 0.512 | 0.222 | 0.309 | 0.503 | 4 | 2 | 0 |
| C# | 107 | 0.500 | 0.084 | 0.144 | 0.503 | 0 | 0 | 0 |
| TypeScript | 52 | 0.600 | 0.058 | 0.105 | 0.506 | 1 | 0 | 0 |
| Rust | 19 | 0.500 | 0.263 | 0.345 | 0.500 | 0 | 0 | 0 |
| **All** | **9,923** | **0.499** | **0.239** | **0.323** | **0.500** | **73** | **79** | **34** |

(`rules_taint` shown; `rules` alone is within 0.02 everywhere. `taint` alone
flags 2.5% of files, precision 0.507.)

## 3. What this means

**The detectors do not tell a vulnerable file from its fixed version.**
Precision and PR-AUC sit at chance in every language. Across all pairs the
detectors flag the fixed version alone about as often (79) as the vulnerable
version alone (73), and a fix removes a finding of its own CWE in **34 of
9,923 pairs (0.34%)**.

This is not the same as "they find nothing". Recall reaches 0.44 in PHP and
0.26 in Ruby: the rules fire on dangerous APIs (`echo $_GET`,
`innerHTML`, `system`, SQL strings) in a large share of these files. But the
same APIs are still there after the fix, because a fix usually changes one
line — adds an escape call, a bounds check, a parameter — and leaves the
surrounding risky code in place. A whole-file, line-pattern detector cannot
see that difference.

Where it can, it sometimes does: in PHP, 250 vulnerable files carry a finding
of the right CWE (mostly XSS and SQL injection), and in 20 of those the fix
removed it.

**Compared with PrimeVul** (C/C++, function level): there the rules reach
PR-AUC 0.0305 against a 0.0268 chance rate — 1.14× chance (1.41× before the
rule fixes below). That measured
whether risky APIs occur more in vulnerable *functions* than in unrelated
benign ones, which is a weaker test. CrossVul's paired design asks the harder
question, and the answer is no better than chance.

**Revision, 30 Nov.** The first run (commit `ddb49d6`) gave precision 0.496,
recall 0.374, F1 0.426, PR-AUC 0.499 overall. It was re-run after two rule false positives fixed on 30 Nov (the SQL rule matched keyword substrings such as `update(` and `from`; the Python `eval`/`exec` rule matched method calls like `model.eval()`).
Recall fell, because those false positives fired on both versions of a file;
precision and PR-AUC stayed at chance, so the conclusion is unchanged.

## 4. Caveats

1. **Label noise.** Every file touched by a security commit is labelled
   vulnerable, even when the vulnerability is in another file of the same
   commit; and a "fixed" file can still contain other weaknesses.
2. **Whole files.** Pairs are near-identical files; a detector that is not
   aware of the changed lines is structurally limited to about chance here.
3. **Small samples:** TypeScript (52), Rust (19) and C# (107) are too small
   for firm per-language conclusions.
4. `.h` headers were analysed as C.

## 4b. Line level — does a finding sit on the line the fix changed?

Added 30 Nov (commit after `7975879`). The fix diff is computed locally from
each pair (no download needed): lines of the vulnerable file that the fix
deleted or replaced, plus the line before each pure insertion. A pair is
**located** when a finding in the vulnerable file sits on such a line.
**Line precision** is the share of all findings in vulnerable files that do;
**chance** is the share of all lines the fixes changed — what the same number
of findings placed at random would score.

| Language | Pairs | Located | Same CWE | Line precision | Chance | Lift |
|---|---|---|---|---|---|---|
| C | 4,408 | 43 | 3 | 0.017 | 0.004 | 4.6× |
| PHP | 2,249 | 198 | 107 | 0.061 | 0.008 | 7.3× |
| JavaScript | 740 | 33 | 18 | 0.053 | 0.006 | 9.1× |
| Java | 604 | 2 | 2 | 0.045 | 0.011 | 4.1× |
| Python | 577 | 22 | 5 | 0.206 | 0.010 | 20.2× |
| Ruby | 489 | 20 | 7 | 0.068 | 0.011 | 6.3× |
| C++ | 484 | 5 | 0 | 0.004 | 0.003 | 1.1× |
| Go | 194 | 6 | 0 | 0.068 | 0.013 | 5.0× |
| C# | 107 | 2 | 0 | 0.105 | 0.020 | 5.3× |
| TypeScript | 52 | 2 | 0 | 0.667 | 0.060 | 11.0× |
| Rust | 19 | 0 | 0 | 0.000 | 0.007 | — |
| **All** | **9,923** | **333 (3.4%)** | **142** | **0.037** | **0.005** | **7.3×** |

(`rules_taint`. Source: `artifacts/reports/crossvul_eval_lines.json`.)

**This refines §3.** At file level the detectors are at chance, but where they
fire they point at the right place far more often than chance: a finding is
about 7× more likely than a random line to be one the fix changed (20× in
Python, 7× in PHP). The limitation is coverage — the vulnerable line is
located in only 3.4% of pairs (8.8% in PHP). The chance rate counts every
line, blank and comment lines included, so the lift is somewhat overstated.

This is the baseline for Phase 2 of `reports/COMPLETION_GUIDE.md`: a detector
change counts as an improvement only if it raises *located* and line
precision here without lowering them elsewhere.

## 4c. Phase 2 — sanitizer awareness and rules from real fixes

To avoid tuning on the numbers being reported, CrossVul was split by fix
commit (crc32 of the commit id): **dev** (7,455 pairs) for tuning, and a
held-out **test** split (2,468 pairs) scored once, after the changes were
final. Fix patterns were mined from dev diffs: the functions fixes most often
add, by language and CWE.

Changes (`app/services/sanitizers.py`, `language_rules.py`,
`vulnerability_service.py`, `taint_service.py`):

1. **Sanitizer awareness.** A finding is dropped when its own line passes the
   value through a sanitizer for the same weakness (XSS: `htmlspecialchars`,
   `esc_html`, `escapeHtml`, `DOMPurify.sanitize`, `h()` …; SQL: `intval`,
   `(int)` casts, `prepare`, `quote`, `escape` …; command: `escapeshellarg`,
   `shlex.quote` …). Taint sinks with a sanitized argument are skipped.
2. **Rules for the vulnerable forms those fixes replace:** PHP
   `echo`/`print`/`<?=` of a variable; Ruby ActiveRecord conditions with `#{}`
   interpolation; jQuery `.html(value)`; Django `mark_safe`/`Markup` of a
   value.

**Held-out test split** (`rules_taint`; scored once at commit `482914a`):

| | Before | After |
|---|---|---|
| Pairs with a finding on a line the fix changed | 69 | **114** (+65%) |
| …with the pair's own CWE | 32 | **75** (2.3×) |
| Line precision / chance | 0.039 / 0.005 (8.4×) | 0.037 / 0.005 (8.1×) |
| Fix removes findings − fix adds findings, per pair | +0.0000 | **+0.0138** |
| — PHP | −0.0104 | **+0.0451** |
| — Ruby / JavaScript / Python | +0.011 / +0.011 / +0.014 | +0.032 / +0.011 / +0.014 |
| File-level precision / PR-AUC | 0.497 / 0.499 | 0.498 / 0.499 |

Dev split, for comparison: located 264 → 432, same-CWE 110 → 248, count
discrimination +0.0047 → +0.0174 (PHP +0.0598).

**Reading it.** The detectors now find the actual vulnerable line in 65% more
pairs, with the right weakness more than twice as often, and a fix now makes
findings disappear more often than appear — most clearly in PHP. File-level
precision is still at chance: a fix changes one line among many risky ones,
so both versions of a file usually stay flagged. That is why the per-pair
count measure, not file-level precision, is the useful target for a
line-pattern detector. The goal set in the completion guide (≥ 0.05 in PHP,
JavaScript, Python and Ruby) is **not met**: PHP is close (0.045 test, 0.060
dev), the others are at 0.01–0.03.

PrimeVul (C/C++) re-measured after the change: unchanged (rules F1 0.0625).

**Step 3 — taint coverage.** The taint engine had no XSS sinks and no
coverage in JavaScript, Java, Go or C#. Framework sources (Laravel,
CodeIgniter, Flask, Django, Tornado, Spring, browser `location`/`document`,
jQuery `.val()`) and XSS sinks (PHP `echo`/`print`, `innerHTML =`,
`res.send`, `.html()`, `HttpResponse`, `Markup`, `getWriter().print`,
`fmt.Fprintf(w, …)`) were added. Held-out test split, scored once:

| Taint engine alone | Before | After |
|---|---|---|
| Pairs with a finding on a changed line | 12 | **20** |
| …with the pair's own CWE | 9 | **16** |
| Line precision / chance | 3.4× | **6.3×** |

The combined detectors stay at 114 located pairs (line precision 8.3× chance):
the rules already flag most of those lines, and taint now adds the
source-to-sink evidence behind them. Taint stays thin in JavaScript, Python
and Java for a structural reason: input usually enters in one file (a
controller) and reaches the page in another (a template), and this engine
follows data within one file only.

## 5. What would improve it

- **Diff-aware scoring:** done — §4b.
- **Sanitizer awareness in rules** (first pass done — §4c): most XSS/SQL fixes add `htmlspecialchars`,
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
