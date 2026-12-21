# Repository cleanup and research index

## Layout after cleanup

| Path | Responsibility |
|---|---|
| `backend/app/`, `frontend/` | FastAPI, static analysis, language support and web UI |
| `backend/ml/`, `backend/tests/` | Model code, graph pipeline, evaluation and regression coverage |
| [Frozen release](../releases/v1.0/README.md) | Model roles, configuration, known limitations and fingerprint verifier |
| `data/`, `artifacts/` | Local datasets, checkpoints, release copies, graph stores, caches and research evidence |
| [Experiments](experiments/primevul_cpg_sample.py) | PrimeVul sampling code. The original `python -m scripts.primevul_cpg_sample` import path remains supported. |
| `scripts/`, `docs/` | Operational commands and project documentation |
| [Reports](../reports/) | Historical results and scripts with relative imports or fixed paths. See [v2 migration](../reports/primevul_v2/README.md), [optimization](../reports/size_bias_v2/LOSS_REPORT.md) and [final training](../reports/hybrid_v2_results/README.md). |
| [Audit](audit/) | Pre-cleanup inventory, import references, checksums and removal records |

## Decisions

The [inventory](audit/inventory.csv) records paths before reorganization. KEEP covers protected files, uncertain items and operational dependencies. ARCHIVE means a verified source snapshot was taken while retaining the original paths. DELETE records confirmed generated material. The audit excluded Git internals, installed virtual environment contents and sealed data. It used path metadata for exclusions. File sizes are logical bytes. Active application database and SQLite sidecars were excluded from duplicate hashing.

- **Removed** 75 bytecode files with existing sources, 22 Ruff cache entries, five pytest cache files and one accidental root Git diff transcript. The [removal list](audit/removal-plan.csv) also includes 27 empty pilot scratch directories. Another [18 empty cache directories](audit/cache-directories.txt) were removed. All file hashes were checked before deletion. No nonempty experiment folder was deleted.
- **Archived** 93 source files, including 68 from ignored artifact folders and 25 from reports. The local archive `artifacts/research_archive/v1.0-experiment-sources.zip` preserves their paths, with [individual hashes](audit/archive.csv). SHA-256 `858801eb7493ea94355fba61f4b64148ab7ca7db4def88697c733b37c4b61d6e`. It is Git-ignored and on the same disk. Retain it with local artifacts. Historical scripts may contain training commands. The v1.0 training freeze remains in effect.
- **Retained** [32 identical-content groups](audit/duplicates.csv), including deployment copies and historical evidence. Of [79 reviewed report package members](audit/report-packages.csv), 71 matched loose files. Packages retain distribution and provenance value. [36 logs](audit/experiment-logs.csv) were screened for traceback and memory error markers. No markers were found. An incomplete run or empty log alone was insufficient evidence for deletion.
- **Dependencies** are listed in the [Python import inventory](audit/imports.csv) and [module reference review](audit/module-review.csv). Text matches cannot prove reachability or rule out dynamic loading. The only zero-reference script in that review was the sampling command. Its implementation moved to research with a compatibility entry point. No production module or test was removed.

## Space and verification

Removed files totaled 1,178,739 bytes (1.12 MiB). The new local ZIP uses 229,423 bytes. These figures exclude the audit records and filesystem allocation overhead. No large cache or checkpoint was discarded to increase the space figure.

- Both frozen checkpoint and vocabulary hashes matched. Both models loaded on CPU with best epoch 2. The application checkpoint reader now accepts in-memory inference weight streams with restricted weight loading and preserves existing filesystem loading.
- [746 input and artifact fingerprints](audit/integrity.json) matched before and after cleanup. This covers unsealed dataset files including the CrossVul archive as a whole, multilingual assets, and v2 development artifacts. The 13 resume checkpoints were compared separately. Existing verification records matched the v2 sources, manifests, tokenizer outputs, feature databases and vocabulary. Aligned train and validation contain 158,005 and 15,567 functions respectively, with no shared IDs or projects. This checks preservation and recorded fingerprints, not individual labels or sealed split contents.
- Offline regression selection across 31 files passed 995 tests. One opt-in real-model API scoring test was skipped. FastAPI started with an isolated temporary store and returned HTTP 200 and status ok from `/health`. Production, model, research and compatibility imports passed. No training or test split evaluation occurred.
