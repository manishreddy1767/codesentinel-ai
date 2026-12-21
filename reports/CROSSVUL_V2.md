# CrossVul v2 dataset and graph audit

21 December 2026 · Offline corpus checks only

**10,298 functions across 309 projects and 331 commit IDs passed isolation checks.** The graph extractor accepted 8,811 (85.56%). The largest gaps are PHP and TypeScript. All five TypeScript validation positives failed graph extraction, so graph-only validation recall for that language is undefined.

## Source and isolation

The build used CrossVul (Zenodo 4734050, CC BY 4.0) from `data/crossvul/raw/dataset.zip`, SHA-256 `fc4ede963de65239b07b64fe0b8fe559d283c6fc742120642022b8eaa30a1bef`. It processed 5,031 paired files and skipped one oversized pair. TypeScript, Rust and C# join the six historical multilingual languages. C/C++ stays in its existing pipeline.

Named multi-line functions overlapping before-fix changes receive label 1. Post-fix functions receive 0. These proxy labels can include unrelated edits or residual vulnerabilities. Repository keys use case-folded GitHub owner/repository names with URL, commit path and .git suffix removed. This merges aliases such as osclass/OSClass and osclass/Osclass. Forks, renames and semantic clones remain possible.

The builder checks historical CrossVul processed, processed_clean and project_split/processed partitions plus the existing commit split rule for all candidates. A project, commit ID, CVE, exact SHA-256 or whitespace-collapsed SHA-256 with multiple roles disqualifies every matching row. Same-role reuse across versions is allowed. Holdouts therefore have historical exposure. Whitespace collapse can merge meaningful string or indentation differences. Deterministic ordering selects one eligible copy per normalized hash. Version-specific IDs derive from those hashes.

**Verified zero** retained exact duplicates, normalized duplicates, conflicting labels, repeated IDs, cross-split projects, commits, CVEs and historical role crossings. The audit rehashed the source archive, nine legacy files and four outputs. It checked retained labels against the quarantine ledger. There were 575 conflicting exact groups and 703 conflicting normalized groups before filtering.

Of 88,001 candidates, 77,703 entered the metadata-only quarantine ledger. Overlapping tags include 77,032 mixed projects, 47,149 mixed commits, 58,297 mixed CVEs, 59,278 mixed exact hashes, 59,576 mixed normalized hashes, 1,362 exact and 1,661 normalized label conflicts, 14 decoding losses and 386 redundant copies. Counts refer to rows. Retaining just 11.7% strongly favors repositories with consistent split histories.

## Language coverage

Split cells show functions (positives). Project counts are 246 training, 31 validation and 32 test. Graph failures are recorded as parse failures and remain in the source corpus. Unknown counts measure node occurrences across successful graphs.

| Language | Train | Validation | Test | Graphs | Failed | Unknown / nodes |
|---|---:|---:|---:|---:|---:|---:|
| csharp | 787 (79) | 324 (17) | 23 (5) | 1026 | 108 | 7 / 39152 |
| go | 437 (29) | 6 (1) | 155 (12) | 598 | 0 | 2 / 47105 |
| java | 1573 (83) | 142 (1) | 95 (4) | 1725 | 85 | 0 / 67243 |
| javascript | 755 (46) | 65 (8) | 115 (6) | 753 | 182 | 2 / 45357 |
| php | 1318 (88) | 233 (30) | 213 (24) | 797 | 967 | 8 / 61888 |
| python | 2276 (128) | 266 (6) | 51 (6) | 2593 | 0 | 0 / 119134 |
| ruby | 902 (46) | 3 (1) | 31 (2) | 936 | 0 | 0 / 22208 |
| rust | 215 (26) | 82 (1) | 11 (1) | 308 | 0 | 29 / 10991 |
| typescript | 153 (26) | 42 (5) | 25 (5) | 75 | 145 | 0 / 4067 |
| Total | 8416 (551) | 1163 (70) | 719 (65) | 8811 | 1487 | 48 / 417145 |

Only 7,201 training graphs contributed to the 310 known graph-kind/node-type entries. ID 0 handles unknowns. The saved vocabulary passed reload and set equality checks and its hash stayed fixed through holdout auditing. Unknown counts were 0/320,449 training, 38/59,920 validation and 10/36,776 test. The nine unseen pairs were `AST/const_declaration` (1), `AST/lock_statement` (3), `AST/range_expression` (29), `AST/throw_expression` (4), `CFG/cast_expression` (1), `CFG/const_declaration` (1), `CFG/lock_statement` (3), `CFG/member_expression` (2), `CFG/throw_expression` (4).

## Truncation and selection bias

GraphCodeBERT tokenization used 512-token windows, 128 overlap and at most eight chunks. Plain cuts use all functions. Graph-guided cuts and pruning use successful graphs only, with statement coarsening and budgets of 512 nodes and 2,048 edges. Counts below pool splits. The two cut columns have different denominators.

| Language | Negative rows | Graphs | Plain cut | Guided cut | Pruned | Positive rows | Graphs | Plain cut | Guided cut | Pruned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| csharp | 1033 | 934 | 6 | 6 | 1 | 101 | 92 | 2 | 2 | 1 |
| go | 556 | 556 | 5 | 7 | 10 | 42 | 42 | 2 | 2 | 2 |
| java | 1722 | 1641 | 8 | 8 | 1 | 88 | 84 | 1 | 1 | 0 |
| javascript | 875 | 700 | 8 | 8 | 7 | 60 | 53 | 4 | 3 | 3 |
| php | 1622 | 739 | 39 | 17 | 8 | 142 | 58 | 7 | 7 | 5 |
| python | 2453 | 2453 | 8 | 9 | 4 | 140 | 140 | 4 | 4 | 1 |
| ruby | 887 | 887 | 0 | 0 | 0 | 49 | 49 | 0 | 1 | 1 |
| rust | 280 | 280 | 5 | 5 | 1 | 28 | 28 | 2 | 2 | 0 |
| typescript | 184 | 61 | 3 | 0 | 0 | 36 | 14 | 2 | 0 | 0 |
| Total | 9612 | 8251 | 82 | 60 | 32 | 686 | 560 | 24 | 22 | 13 |

Positive functions had higher plain truncation (3.50% vs 0.85%), guided truncation (3.93% vs 0.73%), pruning (2.32% vs 0.39%) and parse failure (18.37% vs 14.16%). These are descriptive differences. They do not establish whether vulnerable lines were lost. Prioritize PHP and TypeScript fragment parsing, then check changed-line retention before increasing budgets. Report source coverage alongside any future graph metrics. Single-positive validation groups and language mix limit comparisons.

## Reproduction and preservation

Run from a fresh output location with the original inputs, the cached tokenizer and the repository environment. Both builders refuse existing destination directories.

```powershell
$env:PYTHONPATH = 'backend'
$env:HF_HUB_OFFLINE = '1'
.venv\Scripts\python.exe -B -m backend.ml.preprocessing.crossvul_v2
.venv\Scripts\python.exe -B -m backend.ml.preprocessing.audit_crossvul_v2
```

- `data/crossvul/v2/manifest.json` pins inputs, train/valid/test and quarantine JSONL hashes.
- `artifacts/crossvul/v2/audit.json` contains split, language and class counts, tokenizer fingerprint and limits. `graph_audit.jsonl` records individual outcomes and graph digests.
- `artifacts/crossvul/v2/node_types.json` has SHA-256 `74c10435c3661e658a6ee37f0b6340f53e4d7b1bda66fffaefd5a0c93a1602c6`. Keep its IDs separate from the C/C++ models.
- Both C/C++ vocabularies retained SHA-256 `659c81a019c7b6636ce6ef37865a64568f798385aed4ccc2b1362dcdaa934943`. The v1.0 verifier confirmed Hybrid R-GCN V2 and GATv2 checkpoint fingerprints.
- 216 targeted tests passed. Ruff and git diff --check passed after import cleanup. No training, embedding generation, model evaluation or PrimeVul test access.

An independent in-memory rebuild reproduced all four output hashes byte for byte. No retained normalized hash had an opposing label in any of the nine legacy files.
