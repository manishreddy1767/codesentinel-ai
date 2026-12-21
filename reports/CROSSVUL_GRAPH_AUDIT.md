# CrossVul and multilingual graph audit

21 December 2026 · Local, read-only dataset analysis and frozen encoder inference

## Decision

Use the existing project split as a starting point for a separately versioned split. Resolve repository aliases and shared CVEs before claiming independent evaluation. Keep the current files for historical reproducibility. The six-language function corpus supports exploratory weakly supervised research. Neither the labels nor the smoke tests establish real-world vulnerability detection accuracy.

## CrossVul source

The local CrossVul v2 ZIP matched the [dataset card](MULTILANG_DATASET_CARD.md) MD5 `aa95465e9dc98ce222ab2f3aa7af5997`. Its 27,476 matched archive members form 13,738 before/after pairs. The registered evaluator maps 9,925 pairs to 11 languages. Two exceed the 1,000,000-byte per-file cap, leaving 9,923 eligible pairs. Each pair provides a pre-fix positive proxy and a post-fix negative proxy, giving artificial 50% prevalence.

| Language | Raw pairs before size cap | Project split positive functions | Negative functions | Positive rate |
| --- | ---: | ---: | ---: | ---: |
| C | 4409 | — | — | — |
| C++ | 484 | — | — | — |
| PHP | 2249 | 1213 | 20254 | 5.65% |
| JavaScript | 740 | 342 | 5807 | 5.56% |
| Java | 604 | 571 | 11706 | 4.65% |
| Python | 577 | 557 | 12938 | 4.13% |
| Ruby | 489 | 374 | 5457 | 6.41% |
| Go | 195 | 226 | 2640 | 7.89% |
| C# | 107 | — | — | — |
| TypeScript | 52 | — | — | — |
| Rust | 19 | — | — | — |
| Kotlin | 0 | — | — | — |
| Swift | 0 | — | — | — |

Counts use the evaluator extension map, including .h as C. Dashes indicate no function corpus for that language. File pairs and functions have different units. The remaining archive categories include Other and non-source files.

- Among 19,846 eligible file versions, 17,686 distinct byte hashes leave 2,160 repeated occurrences. 803 distinct hashes occur under both proxy labels. Two files are empty after whitespace stripping.
- 59 pairs are byte-identical and 82 have identical whitespace-split tokens, including those 59. A change in a CVE-linked commit does not establish a vulnerability in every file.
- Under the historical commit partition, development has 7,455 pairs from 1,231 projects and test has 2,468 pairs from 580 projects. They share 349 case-normalized projects. Use that protocol for historical comparisons only.

## Function datasets

All three variants under `data/multilang/` derive from CrossVul despite their primevul-prefixed filenames. The audit inspected split membership, code hashes and labels, including CrossVul holdouts. No test predictions, model selection, PrimeVul data access or training occurred.

| Directory | Train positive / total | Validation positive / total | Test positive / total | Overall positive | Negative to positive |
| --- | ---: | ---: | ---: | ---: | ---: |
| processed | 1,742 / 34,951 | 821 / 13,772 | 842 / 14,158 | 3,405 / 62,881 (5.41%) | 17.47 to 1 |
| processed_clean | 1,741 / 34,786 | 821 / 13,772 | 842 / 14,158 | 3,404 / 62,716 (5.43%) | 17.42 to 1 |
| project_split/processed | 2,273 / 43,306 | 509 / 9,383 | 501 / 9,396 | 3,283 / 62,085 (5.29%) | 17.91 to 1 |

The [builder](../backend/ml/preprocessing/build_crossvul_functions.py) labels changed pre-fix functions positive and post-fix functions negative. Refactoring can create false positives. Unfixed issues and changes elsewhere can create false negatives. The saved build summary reports 21,397 exact duplicates and 1,322 conflicting-label removals. These are historical builder counts. The audit did not relabel examples or estimate a human-confirmed noise rate.

Every stored function SHA-256 matched its text. No empty functions, missing CVEs or mismatches against archive project metadata were found. Missing or unspecified CWE counts were 3,169, 3,163 and 3,162 respectively. Exclude unknown CWEs from per-CWE claims or report them separately.

### Leakage and duplicate checks

Each triple is train–validation / train–test / validation–test. Counts are distinct shared keys. Project keys use lowercased owner/repository names with trailing slashes removed. Code normalization collapses whitespace using Python split and join. It can merge semantically distinct strings and misses renamed clones.

| Variant | Projects | CVEs | Normalized code hashes | Excess normalized rows overall | Normalized hashes with both labels |
| --- | --- | --- | --- | ---: | ---: |
| Original | 114 / 130 / 76 | 56 / 75 / 19 | 84 / 71 / 70 | 677 | 127 |
| Cleaned | 114 / 130 / 76 | 56 / 75 / 19 | 0 / 0 / 70 | 512 | 119 |
| Project | 0 / 1 / 0 | 4 / 6 / 0 | 0 / 0 / 0 | 0 | 0 |

All three variants had unique exact function text within each corpus and zero pairwise overlap in commit IDs and function IDs. Cleaning removed 165 training rows. It left 7,397 validation and 7,544 test functions from training projects.

**Project split defect.** Training contains 16 rows from `osclass/OSClass` and test contains 28 from `osclass/Osclass`. Both names normalize to the same GitHub repository. ZoneMinder also has two spellings within validation. Shared CVEs indicate possible related fixes across projects. They do not prove identical patches.

**Cross-protocol contamination.** Exact hashes from cleaned commit-split training appear in 4,950 of 9,383 project validation rows (237 positives) and 4,984 of 9,396 project test rows (241 positives). A checkpoint exposed to the older training set cannot receive an independent assessment on these full cohorts.

### Existing chunk artifacts

Full chunk files matched the corresponding source rows one-to-one by ID, SHA-256, project and target. This checks identity rather than retokenizing the corpus. Derived undersampled files are training subsets and were excluded from prevalence calculations.

| Chunk directory | Train chunks / truncated functions | Validation | Test |
| --- | ---: | ---: | ---: |
| chunked | 50,574 / 504 | 20,408 / 222 | 20,815 / 215 |
| project_split/chunked and chunked_length, each | 63,207 / 624 | 14,071 / 161 | 13,562 / 145 |

Project training truncation affected 115 of 2,273 positives (5.06%) and 509 of 41,033 negatives (1.24%). Measure retained changed-line coverage before reusing this window policy. These counts describe existing chunk files, independent of the synthetic GraphCodeBERT test.

## Bounded GraphCodeBERT verification

One [synthetic function per registered language](../backend/tests/test_multilingual_registry.py), 13 total. Local microsoft/graphcodebert-base cache revision `2b0488a7bb0eefc7041f1bb2cad1ab26b0da269d`. Frozen evaluation mode, torch inference mode, batch one, 128 positions, overlap 16, maximum one chunk per function. No dataset functions entered inference. The encoder ignored unused language-model head weights. No classifier was invoked.

| Language | BPE tokens | Coarsened nodes | Aligned | Unknown node types (rows) | Directed edges including reverse | DFG events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| c | 9 | 10 | 9 | 0 | 22 | 2 |
| cpp | 14 | 11 | 10 | 0 | 24 | 3 |
| python | 12 | 8 | 7 | 1 | 18 | 2 |
| javascript | 9 | 7 | 6 | 1 | 16 | 2 |
| typescript | 12 | 7 | 6 | 1 | 16 | 2 |
| java | 14 | 7 | 6 | 1 | 16 | 2 |
| go | 15 | 9 | 8 | 2 | 20 | 2 |
| rust | 14 | 7 | 6 | 3 | 16 | 2 |
| csharp | 16 | 7 | 6 | 1 | 16 | 2 |
| php | 10 | 8 | 7 | 0 | 18 | 2 |
| ruby | 11 | 7 | 6 | 3 | 16 | 2 |
| kotlin | 13 | 7 | 6 | 3 | 16 | 2 |
| swift | 14 | 8 | 7 | 4 | 18 | 2 |
| Total | 163 | 103 | 90 | 20 | 232 | 27 |

All 13 token sequences decoded exactly with no unknown tokens or truncation. All 90 source-bearing nodes aligned. The 13 synthetic FUNCTION_EXIT nodes lack source spans and received zeros. Each matched 768-dimensional row was finite and nonzero. FP16 conversion remained finite. PyG conversion combined 768 semantic values with five structural features, produced finite 773-column matrices and validated edge bounds against the 34-relation schema.

Primary and secondary release vocabulary bytes were identical (SHA-256 `659c81a019c7b6636ce6ef37865a64568f798385aed4ccc2b1362dcdaa934943`). Unknown node ID 0 occurred in 20 of 103 rows, including 4 of 8 Swift rows. Input dimensions are compatible. The frozen C/C++ vocabulary loses distinctions across languages, and these examples do not measure language understanding, long-input behavior, all relation types or classifier accuracy.

On the RTX 4050 Laptop GPU, model setup took 8.64 s and the synchronized fixture loop took 1.54 s, including graph work. Peak PyTorch CUDA allocation was 483.3 MiB. This excludes process startup, driver memory and other processes.

## Recommended next steps

1. Create a new version with canonical repository IDs, grouping related CVEs and duplicate clusters before splitting. Check alias histories, forks and near-duplicates. Keep original artifacts for historical comparisons.
2. Audit changed-line evidence on a stratified sample, prioritize conflicting labels and truncated positives, and report class-specific extraction coverage. Retain natural validation prevalence.
3. For future multilingual work, fit a separate training-only vocabulary and measure unknown rates per language. Preserve the frozen C/C++ vocabulary. Acquire independent examples for absent languages and more evidence for sparse languages before making performance claims.
