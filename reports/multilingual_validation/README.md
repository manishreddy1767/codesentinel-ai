# CodeSentinel multilingual fixture evaluation

23 December 2026 - Local, offline - 197 synthetic snippets - 13 languages - 17 expected CWE categories

**Static analysis found 92 of 113 labeled vulnerable snippets. It missed every new vulnerable pair member.** The frozen Hybrid R-GCN V2 classifier flagged none of the 32 C/C++ snippets it could score. The two systems were evaluated independently, with no fusion or retuning.

[Per-case comparison](CASES.md) - [Source, findings and exact scores](results.json) - [Evaluation script](evaluate.py)

## Static analysis

| Cohort | Vulnerable | Benign | TP | FP | TN | FN | Expected CWE and line detected |
|---|---:|---:|---:|---:|---:|---:|---:|
| Existing regression fixtures | 92 | 63 | 92 | 0 | 63 | 0 | 92/92 |
| New matched pairs | 21 | 21 | 0 | 0 | 21 | 21 | 0/21 |
| Total | 113 | 84 | 92 | 0 | 84 | 21 | 92/113 |

Recall was **81.4%**, precision 100%, specificity 100% and snippet accuracy 89.3%. Each snippet counts once. A positive means at least one finding of any severity. A successful CWE and line match requires at least one finding with both the expected CWE and the expected 1-based line.

| Language | Expected vulnerable | Expected benign | TP | FP | TN | FN | CWE and line hits / positives | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C | 11 | 8 | 6 | 0 | 8 | 5 | 6/11 | 54.5% |
| C++ | 8 | 6 | 3 | 0 | 6 | 5 | 3/8 | 37.5% |
| Python | 13 | 13 | 12 | 0 | 13 | 1 | 12/13 | 92.3% |
| Java | 7 | 4 | 6 | 0 | 4 | 1 | 6/7 | 85.7% |
| JavaScript | 10 | 10 | 9 | 0 | 10 | 1 | 9/10 | 90.0% |
| TypeScript | 5 | 4 | 4 | 0 | 4 | 1 | 4/5 | 80.0% |
| Go | 9 | 6 | 8 | 0 | 6 | 1 | 8/9 | 88.9% |
| Rust | 7 | 4 | 6 | 0 | 4 | 1 | 6/7 | 85.7% |
| C# | 8 | 4 | 7 | 0 | 4 | 1 | 7/8 | 87.5% |
| PHP | 12 | 10 | 11 | 0 | 10 | 1 | 11/12 | 91.7% |
| Ruby | 10 | 7 | 9 | 0 | 7 | 1 | 9/10 | 90.0% |
| Kotlin | 6 | 4 | 5 | 0 | 4 | 1 | 5/6 | 83.3% |
| Swift | 7 | 4 | 6 | 0 | 4 | 1 | 6/7 | 85.7% |

### CWE accuracy and missed cases

All 92 detected positives included the expected CWE on the expected line. End-to-end CWE coverage was 92/113 (81.4%). Counting the 121 individual findings separately, 120 matched the expected CWE and 117 matched the CWE and line. Cases 14, 41 and 88 also reported the expected SQL CWE one line earlier. Case 51 reported an additional CWE-119 alongside the expected CWE-843 for Rust. That additional label was unmatched. Extra findings on labeled positives are distinct from false-positive snippets on benign inputs.

| Expected CWE | Expected cases | Exact matches | Missed |
|---|---:|---:|---:|
| CWE-78 | 18 | 18 | 0 |
| CWE-79 | 12 | 12 | 0 |
| CWE-89 | 18 | 18 | 0 |
| CWE-95 | 5 | 5 | 0 |
| CWE-98 | 1 | 1 | 0 |
| CWE-119 | 1 | 1 | 0 |
| CWE-120 | 3 | 3 | 0 |
| CWE-125 | 2 | 0 | 2 |
| CWE-134 | 4 | 2 | 2 |
| CWE-242 | 1 | 1 | 0 |
| CWE-295 | 1 | 1 | 0 |
| CWE-327 | 13 | 13 | 0 |
| CWE-416 | 2 | 0 | 2 |
| CWE-502 | 8 | 8 | 0 |
| CWE-787 | 2 | 0 | 2 |
| CWE-798 | 21 | 8 | 13 |
| CWE-843 | 1 | 1 | 0 |

The 21 static false negatives were the 13 hardcoded arguments to the synthetic credential check (CWE-798) and four patterns in each of C and C++: unchecked array read (CWE-125), unchecked array write (CWE-787), reading after free (CWE-416), and uncontrolled format text passed to fprintf (CWE-134). Each had a benign counterpart. No benign snippet triggered an alert.

## Frozen model only

| Language | Eligible | Scored | TP | FP | TN | FN | Unscored positive |
|---|---:|---:|---:|---:|---:|---:|---:|
| C | 19 | 18 | 0 | 0 | 8 | 10 | 1 |
| C++ | 14 | 14 | 0 | 0 | 6 | 8 | 0 |
| Total | 33 | 32 | 0 | 0 | 14 | 18 | 1 |

The CUDA run used Hybrid R-GCN V2 epoch 2 at its frozen threshold of 0.642432451248169. Checkpoint SHA-256 was 080ec628089a2c636a23f824aeacae13de408c4d820ea4a7014c451a01015ba0. All scored snippets produced one function score each with no reported truncation. Scores ranged from 0.1634 to 0.4518. The highest score was on benign bounded copy case 95. No score reached the threshold. Precision is undefined because there were zero predicted positives. Scored recall was 0/18 and coverage-adjusted recall was 0/19. The model outputs a binary function prediction, so CWE accuracy and line localization do not apply.

Case 5 is a C global credential declaration with no function. It returned no usable graph and was counted as unscored. The remaining 164 snippets across 11 languages returned the expected unsupported-language status. They were excluded from ML confusion counts.

## Interpretation and reproduction

The [existing corpus](../../backend/tests/test_language_corpus.py) is a regression set labeled for rule behavior. Some labels indicate a policy warning about a risky construct rather than a proven exploitable defect. The new tests use a synthetic authentication contract under which the single argument is the credential. They assume external text and indices can be user-controlled and the lifetime example receives a valid owned allocation or null. The paired cohort tests selected patterns, including identical source across C and C++. Counts do not estimate production prevalence or performance on full repositories. No submitted snippets were executed. No dataset, training or test split was used.

The script calls the production analyzer and ML scoring service directly with explicit language IDs. Run from the repository root with the frozen release and local encoder available to regenerate results.json. These Markdown tables describe the recorded run.

~~~powershell
$env:PYTHONPATH = "backend"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
.venv\Scripts\python.exe -B -m reports.multilingual_validation.evaluate
~~~
