# M9.7 · CodeSentinel AI storage audit

## Post-cleanup inventory and verification

**Only disposable caches were removed.** The original inventory below remains a historical baseline. The 127 untracked files matched the original 787,670-byte total before removal. Each path was restricted to the cache names below and checked for reparse points. No dataset, weight, SQLite file, experiment, virtual environment or research cache was moved or removed. No external backup or restoration was verified. No further removal is authorized by this inventory.

| Removed files | Count | Bytes |
|---|---:|---:|
| Pytest metadata and cached test IDs | 5 | 152,385 |
| Ruff metadata and versioned cache entries | 64 | 61,350 |
| Backend CPython bytecode | 57 | 561,680 |
| Research CPython bytecode | 1 | 12,255 |

All targeted files were absent after removal. The subsequent inventory counted 39,892 files and 82,566,923,697 logical bytes including the initial 18,176-byte audit, before this update. Empty cache directories were left in place. The balance reconciles to the original inventory plus the audit minus the removed files. Actual allocated disk space freed was not measured.

### Minimum production handoff

For a full UI/API deployment with frozen Hybrid inference, retain the following units. A static-only service can omit the optional scoring assets. Use the supplied Dockerfile or a source checkout with the matching dependencies. The source directory sizes cover intact deployment directories rather than a file-by-file pruning proposal.

| Relative path or external asset | Logical bytes | Tracking and role |
|---|---:|---|
| `backend/app/` | 335,613 | 37 tracked files, API, CLI, scanner and workers |
| `backend/ml/` | 681,875 | 88 tracked files, keep shared inference imports intact |
| `frontend/` | 1,029,930 | 25 tracked files for the browser UI |
| `backend/requirements-app.txt`, `backend/requirements-ml.txt` | 695 + 818 | Tracked. Add compatible PyTorch separately for ML |
| `pyproject.toml` | 2,210 | Tracked Python packaging |
| `Dockerfile`, `.dockerignore`, `docker-compose.yml` | 1,636 + 228 + 1,005 | Tracked container deployment option |
| `releases/v1.0/production.json`, `releases/v1.0/hybrid_policy.json` | 3,218 + 491 | Tracked manifest and validation policy |
| `artifacts/releases/v1.0/primary/best_codebert.pt` | 501,188,410 | Ignored, frozen Hybrid R-GCN V2 epoch 2 |
| `artifacts/releases/v1.0/primary/node_types.json` | 3,703 | Ignored, matching vocabulary beside the checkpoint |
| External `models--microsoft--graphcodebert-base` snapshot | 500,202,410 | Outside Git. Six visible assets at revision `2b0488a7bb0eefc7041f1bb2cad1ab26b0da269d`. Preserve cache refs, blobs and snapshot layout as well. |
| `data/codesentinel.db` | 32,768 | Ignored mutable state. Keep the entire configured persistent DB volume including account databases, WAL and journals. Never deploy a research dataset as application state. |

The two primary assets, two tracked JSON files and six encoder snapshot files total **1,001,398,232 bytes** before cache metadata, software, runtime dependencies and history. Preserve independent account configuration and secrets securely outside the archive. See [deployment verification](DEPLOYMENT_VERIFICATION.md) for environment and permission requirements.

The [settings](../backend/app/config.py), [loader](../backend/app/services/ml_service.py), [predictor](../backend/ml/hybrid_inference.py) and [container recipe](../Dockerfile) identify these paths. The model builds live features without the training stores. No historical dataset path was found in the active scanner references. The stores remained present during inference checks, so an isolated minimal image build is still untested.

**Verification.** Git listed all 150 runtime directory files, deployment definitions and release metadata. Only `data/README.md` was tracked under data, and no artifact files were tracked. Both audit reports were untracked at inspection. A checkout alone cannot restore ignored assets. The [release verifier](../releases/v1.0/verify.py) passed before and after cleanup for both releases, configurations and vocabularies. Original trained checkpoint SHA-256 values matched the corresponding release entries. See the exact model and vocabulary digests below. Production manifest SHA-256 was `191752ed331d1e8ba55f68ebf4e28ab63dc8d70e0b566a8ceec6a4c228d8b852` and policy SHA-256 was `638001963a6ef65c6c2f73e8c1b8ebae8ec1437776d56b5d28521a03d5c84888`.

After cleanup, the two [frozen scanner tests](../backend/tests/test_hybrid_production.py) passed in 56.34 seconds with 47 warnings. Python 3.14.0 and PyTorch 2.14.1+cu130 ran offline with bytecode and pytest caching disabled. CUDA availability was asserted before testing. Forced CPU and automatic CUDA on the RTX 4050 Laptop passed device, scoring, epoch, threshold, fingerprint, history, Markdown export and mixed ZIP checks. No model training or full-suite rerun was performed.

### External archive candidates and restore order

**External archival deferred.** These disjoint directory lengths total 78,285,444,930 bytes. They describe possible backup scope, not reclaimable space. All are untracked. Preserve the exact relative paths and restore in the sequence below for a complete research checkout. Restore only the relevant groups for an individual workflow. Keep the live production assets, the 842,674-byte secondary release directory, Git history, tracked research code, reports and all loose artifact-root scripts, logs and evaluation ledgers locally. Back them up independently as well.

| Order | Directory | Bytes | Dependency and restoration check |
|---|---|---:|---|
| 1 | `data/raw/` | 450,393,428 | Original inputs. Compare hashes before restoring derived splits. |
| 1 | `data/primevul/` | 436,140,894 | Project assignments and split inputs. Verify split fingerprints without reassigning IDs. |
| 1 | `data/multilang/` | 9,004,037,375 | Restore all legacy layouts, token chunks and seed checkpoints together. Historical hashes feed CrossVul isolation checks. |
| 1 | `data/crossvul/` | 416,875,912 | Restore source ZIP, v2 splits and quarantine evidence. Verify against the [dataset audit](CROSSVUL_V2.md). |
| 2 | `artifacts/crossvul/` | 2,179,677 | Match multilingual graph and vocabulary evidence to the restored dataset. |
| 2 | `artifacts/cpg/` | 2,766,456,281 | Restore V1 shards, sample sets and ignored extraction code. [V2 build](primevul_v2/build.py) imports the V1 run module. |
| 2 | `artifacts/manifests/` | 18,057,830 | Match original split IDs to V1 graph indices before migration. |
| 2 | `artifacts/features/` | 25,565,768,040 | Restore V1 stores, schemas and ignored cache module used by [feature migration](primevul_v2/features.py). Keep final evaluation separate from development. |
| 2 | `artifacts/cpg_audit_v2/` | 55,271,563 | Restore baseline code and extraction audit outputs for before/after comparisons. |
| 3 | `artifacts/primevul_v2/` | 27,885,503,675 | Restore graph, manifest and feature trees as one snapshot. Check against the [migration inventory](primevul_v2/README.md). V1 is needed for rebuilding, not ordinary serving. |
| 4 | `artifacts/checkpoints/` | 5,522,934,165 | Preserve every source, paused and resume state. Compare source weights to the release manifest without overwriting the release. |
| 4 | `artifacts/pilots/` | 6,152,557,581 | Restore cohort data, run configuration and checkpoints together before replaying pilot analysis. |
| 5 | `artifacts/evaluation/` | 1,680,061 | Restricted held-out evidence. Verify checksums offline without rescoring or tuning. |
| 5 | `artifacts/logs/` | 562,003 | Restore alongside run IDs and checkpoint paths. |
| 5 | `artifacts/reports/` | 2,165,501 | Retain provenance, experiment records and historical metrics. |
| 5 | `artifacts/research_archive/` | 229,423 | Verify archived bundle hashes before historical reconstruction. |
| 5 | `artifacts/ui-review/` | 4,631,521 | Keep before/after browser evidence separate from tracked documentation images. |

**Backup and restoration procedure**

1. Stop writers, including research jobs, before snapshotting. Record the Git revision, package versions, original path, length and SHA-256 for every file including ignored helper scripts, sidecars and hidden files. Store the inventory separately from the backup. Protect restricted source and held-out material with access controls.
2. Copy the exact trees to independent encrypted storage. Keep database snapshots consistent and preserve links in external caches. Compare every destination hash and file count with the source inventory. A matching total size alone is insufficient.
3. Restore first into a separate checkout of the recorded revision. Recreate the paths above in order without overlaying live data. Check hashes again, validate database integrity on the restored copies, verify graph indices and split identities, and run the release verifier with both complete release directories present.
4. Test representative development loaders and offline CPU/CUDA scanner paths. Retain the original copies until a restore drill succeeds and a separate retention decision is made. Roll back by switching to the untouched originals if validation fails. Never mix held-out evidence into development workflows.

## Original pre-cleanup audit


26 December 2026 · Revision `e60c04f36796aa2bd134e0491450bbf84209999a` · Windows workspace

**82,567,693,191 bytes across 40,018 files** (82.568 GB, 76.897 GiB). Only **787,670 bytes** of disposable caches qualify for routine cleanup. The best opportunity for substantial space savings is a verified offline archive of expensive research outputs. This baseline predates the cache removal recorded above. External archival remains deferred.

## Scope and accounting

Two read-only inventories of `C:/Projects/codesentinel-ai` included hidden files, ignored outputs, Git internals and the active environment. Both totals agree. The snapshot includes the pre-existing untracked deployment report and excludes this new report. No read errors, reparse points or hard-linked files were observed. Volume free space at inventory time was 201,402,499,072 bytes. External caches such as the user's Hugging Face hub, Docker volumes and system temporary directories are outside these totals.

Sizes are sums of file lengths. Directory entries, NTFS allocation rounding, compression, alternate streams and external backups are outside the measurement. A logical byte estimate is not a guarantee of free-space change. Directory tables overlap where parents and children are shown. Only the classification and root tables independently sum to the workspace total.

## Exhaustive classification

| Scope | Files | Logical bytes | GiB |
|---|---:|---:|---:|
| `Production-required` | 161 | 503,282,600 | 0.4687 |
| `Research-preserve` | 2,845 | 27,423,387,570 | 25.5400 |
| `Safely removable` | 127 | 787,670 | 0.0007 |
| `Regenerable` | 36,885 | 54,640,235,351 | 50.8877 |

The following rules assign each file to its first matching category. Classification is conservative. Regenerable files are retained pending verification.

1. **Safely removable** — contents of `.pytest_cache/` and `.ruff_cache/`, plus generated `*.pyc` inside `__pycache__` under backend and research. These files are untracked. Wait until tests, servers and editors have stopped using them.
2. **Regenerable environment** — the entire `.venv/` including installed package caches. Keep the working environment until a replacement passes offline inference and regression checks. Recreating a CUDA installation may require substantial downloads.
3. **Production-required** — retain the deployment unit as a whole. This includes `backend/app/`, `backend/ml/`, `frontend/`, the app and ML requirements files, `pyproject.toml`, Dockerfile, Compose file, Docker ignore file, `releases/v1.0/{production,hybrid_policy}.json`, the entire primary release directory and `data/codesentinel.db`. Some modules are shared with research. This is a preservation boundary, not a minimal import list. Protect future account databases and journals too. The offline encoder and tokenizer cache must also be backed up separately.
4. **Regenerable research caches** — files ending in `.sqlite3`, `-shm`, `-wal` or `_chunked.jsonl` under `artifacts/features/`, `artifacts/primevul_v2/features/`, `data/multilang/chunked/` and the `chunked/` and `chunked_length/` directories under `data/multilang/project_split/`. These comprise 25 artifact files (50,451,132,968 bytes) and nine multilingual files (514,915,942 bytes). Keep each database and sidecars together. Rebuilds may depend on ignored scripts, exact environments and historical snapshots.
5. **Research-preserve** — everything else. This includes project history and supporting engineering files, test fixtures, CI, release verification code, secondary weights, original and processed datasets, labels, split manifests, vocabulary and relations, CPG shards, preprocessing scripts, experimental and recovery checkpoints, logs, policies, audit ledgers, reports, screenshots and uncommitted work. Keep all data even when byte-identical.

## Workspace inventory

| Scope | Files | Logical bytes | GiB |
|---|---:|---:|---:|
| `Root files only` | 12 | 91,871 | 0.0001 |
| `artifacts` | 1,928 | 68,480,316,565 | 63.7773 |
| `data` | 54 | 10,307,481,676 | 9.5996 |
| `.venv` | 36,851 | 3,674,186,441 | 3.4219 |
| `.git` | 582 | 53,450,777 | 0.0498 |
| `reports` | 190 | 47,833,754 | 0.0445 |
| `backend` | 265 | 2,127,613 | 0.0020 |
| `frontend` | 25 | 1,029,930 | 0.0010 |
| `research` | 13 | 687,486 | 0.0006 |
| `docs` | 4 | 170,894 | 0.0002 |
| `.pytest_cache` | 5 | 152,385 | 0.0001 |
| `.ruff_cache` | 64 | 61,350 | 0.0001 |
| `scripts` | 9 | 54,693 | 0.0001 |
| `.github` | 7 | 24,764 | 0.0000 |
| `releases` | 9 | 22,992 | 0.0000 |

### Artifact and dataset directories

| Scope | Files | Logical bytes | GiB |
|---|---:|---:|---:|
| `artifacts/primevul_v2` | 714 | 27,885,503,675 | 25.9704 |
| `artifacts/features` | 29 | 25,565,768,040 | 23.8100 |
| `data/multilang` | 39 | 9,004,037,375 | 8.3857 |
| `artifacts/pilots` | 219 | 6,152,557,581 | 5.7300 |
| `artifacts/checkpoints` | 28 | 5,522,934,165 | 5.1436 |
| `artifacts/cpg` | 779 | 2,766,456,281 | 2.5765 |
| `artifacts/releases` | 4 | 502,034,787 | 0.4676 |
| `data/raw` | 3 | 450,393,428 | 0.4195 |
| `data/primevul` | 4 | 436,140,894 | 0.4062 |
| `data/crossvul` | 6 | 416,875,912 | 0.3882 |
| `artifacts/cpg_audit_v2` | 53 | 55,271,563 | 0.0515 |
| `artifacts/manifests` | 7 | 18,057,830 | 0.0168 |
| `artifacts/ui-review` | 63 | 4,631,521 | 0.0043 |
| `artifacts/crossvul` | 3 | 2,179,677 | 0.0020 |
| `artifacts/reports` | 12 | 2,165,501 | 0.0020 |
| `artifacts/evaluation` | 2 | 1,680,061 | 0.0016 |
| `artifacts/logs` | 4 | 562,003 | 0.0005 |
| `artifacts/research_archive` | 1 | 229,423 | 0.0002 |

Direct children that are files are included only in their parent totals. For example, the artifact root contains training scripts, logs, overnight status and the test-evaluation ledger. These are evidence.

### High-impact subtrees

| Scope | Files | Logical bytes | GiB |
|---|---:|---:|---:|
| `artifacts/features/primevul_project_disjoint` | 29 | 25,565,768,040 | 23.8100 |
| `artifacts/primevul_v2/features` | 22 | 25,176,925,642 | 23.4478 |
| `artifacts/features/primevul_project_disjoint/development` | 14 | 23,121,329,818 | 21.5334 |
| `data/multilang/project_split` | 23 | 6,627,581,784 | 6.1724 |
| `artifacts/pilots/stability42` | 97 | 6,137,608,449 | 5.7161 |
| `data/multilang/project_split/checkpoints` | 10 | 5,969,987,967 | 5.5600 |
| `artifacts/checkpoints/rtx4050` | 14 | 3,514,395,734 | 3.2730 |
| `artifacts/cpg/primevul_project_disjoint` | 734 | 2,728,959,441 | 2.5415 |
| `artifacts/primevul_v2/cpg` | 689 | 2,655,238,320 | 2.4729 |
| `artifacts/features/primevul_project_disjoint/final_evaluation` | 7 | 2,444,413,402 | 2.2765 |
| `artifacts/checkpoints/primevul_v2` | 14 | 2,008,538,431 | 1.8706 |
| `data/multilang/checkpoints` | 5 | 1,990,002,020 | 1.8533 |
| `artifacts/releases/v1.0` | 4 | 502,034,787 | 0.4676 |
| `artifacts/releases/v1.0/primary` | 2 | 501,192,113 | 0.4668 |
| `data/primevul/project_split` | 4 | 436,140,894 | 0.4062 |
| `data/crossvul/raw` | 1 | 367,000,512 | 0.3418 |
| `data/multilang/project_split/chunked` | 5 | 311,742,573 | 0.2903 |
| `data/multilang/project_split/chunked_length` | 4 | 266,756,245 | 0.2484 |
| `data/multilang/chunked` | 4 | 226,449,034 | 0.2109 |
| `data/multilang/processed` | 4 | 80,122,781 | 0.0746 |
| `data/multilang/processed_clean` | 3 | 79,881,756 | 0.0744 |
| `data/multilang/project_split/processed` | 4 | 79,094,999 | 0.0737 |
| `artifacts/primevul_v2/manifests` | 3 | 53,339,713 | 0.0497 |
| `data/crossvul/v2` | 5 | 49,875,400 | 0.0465 |
| `artifacts/cpg/primevul_train_balanced100_seed42` | 19 | 20,807,939 | 0.0194 |
| `artifacts/manifests/primevul_project_disjoint` | 7 | 18,057,830 | 0.0168 |
| `artifacts/cpg/primevul_train_1000_seed42` | 24 | 13,247,542 | 0.0123 |
| `artifacts/pilots/rtx4050_seed42` | 35 | 12,191,022 | 0.0114 |

### Individual files of at least 1 GB

| File | Bytes |
|---|---:|
| `artifacts/primevul_v2/features/development/train.sqlite3` | 21,261,742,080 |
| `artifacts/features/primevul_project_disjoint/development/train.sqlite3` | 19,750,719,488 |
| `artifacts/primevul_v2/features/development/valid.sqlite3` | 2,587,328,512 |
| `artifacts/features/primevul_project_disjoint/development/valid.sqlite3` | 2,409,435,136 |
| `artifacts/features/primevul_project_disjoint/final_evaluation/test.sqlite3` | 2,347,638,784 |
| `artifacts/checkpoints/rtx4050/hybrid-rgcn/seed42/bf16/paused_step_6500.pt` | 1,503,603,215 |
| `artifacts/checkpoints/rtx4050/hybrid-rgcn/seed42/bf16/latest_checkpoint.pt` | 1,503,546,831 |
| `artifacts/checkpoints/primevul_v2/hybrid-rgcn/seed42-g2-w100/latest_checkpoint.pt` | 1,503,545,743 |
| `artifacts/pilots/stability42/hybrid-rgcn/latest_checkpoint.pt` | 1,503,532,239 |
| `artifacts/pilots/stability42/hybrid-gatv2/latest_checkpoint.pt` | 1,491,422,987 |
| `data/multilang/project_split/checkpoints/baseline_seed43/latest_checkpoint.pt` | 1,491,308,205 |
| `data/multilang/project_split/checkpoints/length_stratified_seed42/latest_checkpoint.pt` | 1,491,308,141 |
| `data/multilang/project_split/checkpoints/baseline_seed42/latest_checkpoint.pt` | 1,491,308,141 |
| `data/multilang/checkpoints/latest_checkpoint.pt` | 1,491,308,141 |
| `artifacts/pilots/stability42/codebert/latest_checkpoint.pt` | 1,491,308,077 |
| `artifacts/pilots/stability42/graphcodebert/latest_checkpoint.pt` | 1,488,944,983 |

## Duplicate analysis

For nonempty files outside Git internals, the virtual environment, Ruff, pytest and Python bytecode cache directories, the scan grouped by length, filtered on SHA-256 of the first 4 KiB and compared full-file SHA-256 for remaining candidates. It found 24 groups with 539,450,878 bytes beyond one copy per group. **None of this amount is counted as safe savings.** The check measures exact file equality only. It does not compare normalized source, embedded archive members, SQLite rows or semantic equivalence.

### Dataset pairs and release identities

- **501,188,410 bytes each**, SHA-256 `080ec628089a2c636a23f824aeacae13de408c4d820ea4a7014c451a01015ba0`
  - `artifacts/checkpoints/primevul_v2/hybrid-rgcn/seed42-g2-w100/best_codebert.pt`
  - `artifacts/releases/v1.0/primary/best_codebert.pt`
- **18,446,919 bytes each**, SHA-256 `c9a20533e0b64b7c4110d17fd56717538274d5a4d1f0225a99f198742ee0c064`
  - `data/multilang/processed/primevul_valid.jsonl`
  - `data/multilang/processed_clean/primevul_valid.jsonl`
- **18,001,605 bytes each**, SHA-256 `fc29e452334e033a27f4da07c45e1f513132cff079cb15481f17733eef3f90a1`
  - `data/multilang/processed/primevul_test.jsonl`
  - `data/multilang/processed_clean/primevul_test.jsonl`
- **838,971 bytes each**, SHA-256 `9b6df9e587e53c10d821db28cf9effdfdabaeb51a471bad31a2a4e76263053ea`
  - `artifacts/checkpoints/rtx4050/gatv2/seed42/bf16/best_codebert.pt`
  - `artifacts/releases/v1.0/secondary/best_codebert.pt`
- **3,703 bytes each**, SHA-256 `659c81a019c7b6636ce6ef37865a64568f798385aed4ccc2b1362dcdaa934943`
  - `artifacts/features/primevul_project_disjoint/node_types.json`
  - `artifacts/primevul_v2/features/node_types.json`
  - `artifacts/releases/v1.0/primary/node_types.json`
  - `artifacts/releases/v1.0/secondary/node_types.json`

The two multilingual dataset pairs represent 36,448,524 repeated bytes. Preserve both processed layouts. The [CrossVul v2 audit](CROSSVUL_V2.md) records historical split checks. Identical validation and test files across versions do not mean training data or directory trees are interchangeable. No other exact nonempty dataset file pair was found within the comparison scope.

The primary and secondary checkpoint pairs are intentional release snapshots. [Release verification](../releases/v1.0/verify.py) depends on retained identities. The identical vocabularies are bound to their respective pipelines. Equal file sizes alone would incorrectly group distinct 501,188,410-byte Hybrid weights and several multilingual optimizer checkpoints. Do not link or deduplicate them in place.

### Other matching files

| Bytes each | Matching paths |
|---:|---|
| 292,768 | `artifacts/ui-review/after/index-1440.png`<br>`artifacts/ui-review/before/index-1440.png` |
| 215,103 | `artifacts/ui-review/after/index-820.png`<br>`artifacts/ui-review/before/index-820.png` |
| 96,011 | `artifacts/ui-review/after/index-390.png`<br>`artifacts/ui-review/before/index-390.png` |
| 81,620 | `artifacts/ui-review/after/dashboard-1440.png`<br>`docs/images/dashboard-1440.png` |
| 70,816 | `artifacts/ui-review/after/analysis-results-1440.png`<br>`docs/images/analysis-results-1440.png` |
| 32,768 | `artifacts/features/primevul_project_disjoint/development/train.sqlite3-shm`<br>`artifacts/features/primevul_project_disjoint/development/valid.sqlite3-shm`<br>`artifacts/features/primevul_project_disjoint/final_evaluation/test.sqlite3-shm`<br>`artifacts/primevul_v2/features/development/train.sqlite3-shm`<br>`artifacts/primevul_v2/features/development/valid.sqlite3-shm` |
| 26,541 | `artifacts/pilots/optimization42/focal/batches.json`<br>`artifacts/pilots/optimization42/hard/batches.json`<br>`artifacts/pilots/optimization42/weighted/batches.json` |
| 4,836 | `artifacts/cpg_audit_v2/baseline/backend/ml/graphs/batching.py`<br>`backend/ml/graphs/batching.py` |
| 3,967 | `artifacts/cpg_audit_v2/baseline/backend/app/services/cpg_vulnerability_service.py`<br>`backend/app/services/cpg_vulnerability_service.py` |
| 3,432 | `artifacts/cpg_audit_v2/baseline/backend/app/services/sanitizers.py`<br>`backend/app/services/sanitizers.py` |
| 2,919 | `artifacts/cpg_audit_v2/baseline/backend/ml/graphs/vocabulary.py`<br>`backend/ml/graphs/vocabulary.py` |
| 2,445 | `artifacts/cpg_audit_v2/baseline/backend/ml/graphs/features.py`<br>`backend/ml/graphs/features.py` |
| 1,284 | `artifacts/cpg_audit_v2/baseline/backend/app/services/confidence_service.py`<br>`backend/app/services/confidence_service.py` |
| 1,191 | `artifacts/cpg_audit_v2/baseline/backend/app/services/risk_service.py`<br>`backend/app/services/risk_service.py` |
| 955 | `artifacts/cpg_audit_v2/baseline/backend/app/services/deduplication_service.py`<br>`backend/app/services/deduplication_service.py` |
| 781 | `artifacts/features/primevul_project_disjoint/relations.json`<br>`artifacts/primevul_v2/features/relations.json` |
| 374 | `artifacts/pilots/stability42/gatv2/config.json`<br>`artifacts/pilots/stability42/rgcn/config.json` |
| 372 | `artifacts/pilots/stability42/codebert/config.json`<br>`artifacts/pilots/stability42/graphcodebert/config.json`<br>`artifacts/pilots/stability42/hybrid-gatv2/config.json`<br>`artifacts/pilots/stability42/hybrid-rgcn/config.json` |
| 92 | `data/multilang/project_split/checkpoints/baseline_seed42/supervisor_summary.json`<br>`data/multilang/project_split/checkpoints/length_stratified_seed42/supervisor_summary.json` |

The copies include UI baselines, GitHub documentation assets, archived source snapshots, experimental controls and database shared-memory files. Treat the shared-memory matches as transient observations only.

## Cache lifecycle and dependencies

- **V1 and V2 are distinct.** The [migration report](primevul_v2/README.md) documents 144,313 exact feature reuses and 29,259 regenerations. [Build](primevul_v2/build.py) and [feature migration](primevul_v2/features.py) depend on previous artifacts. V1 includes final-evaluation data absent from the V2 development store. No whole database was shown to be obsolete. Keep held-out outputs isolated.
- **V2 development features** support [V2 research](size_bias_v2/v2_command.py). The [production predictor](../backend/ml/hybrid_inference.py) builds live features independently. Cold storage could reduce the serving machine footprint, but would affect offline experiments until restored.
- **Pilots and checkpoints** contain substantial resume state. A paused checkpoint and a later checkpoint have different sizes. The audit did not establish that an older state can be reproduced or discarded. Preserve them and associated logs together.
- **Temporary files** include five 32,768-byte SQLite shared-memory files, five zero-byte WAL files and one zero-byte V2 run lock. Their names do not establish abandonment. Do not remove them individually. Temporary-looking names inside installed packages are part of the environment.
- **Build residue** — no standalone root build, dist, node_modules or coverage output tree appeared. The virtual environment includes 242,857,706 bytes of Python cache files already counted in its total. Leave package-managed content intact.
- **Empty directories** — `.git/refs/codex`, `.git/refs/tags`, `.venv/Include`, `artifacts/pilots/precision42/scratch`, `artifacts/pilots/size_bias_v2`. No logical file bytes can be recovered. Preserve Git, environment and experiment layout.

## Original cleanup proposal and deferred archive scope

| Order | Routine steps completed above, archive steps deferred | Logical bytes |
|---|---|---:|
| 1 | Clear pytest cache after tests stop | 152,385 |
| 2 | Clear Ruff cache after lint stops | 61,350 |
| 3 | Clear only backend and research generated bytecode | 573,935 |
| **Routine total** | **127 files. No dataset, evidence or model changes.** | **787,670** |
| Optional archive study | Historical V1 development feature directory, including associated metadata | 23,121,329,818 |
| Optional archive study | Stability pilot directory with all checkpoints and supporting evidence | 6,137,608,449 |

Archive figures are gross directory lengths, not deletion recommendations. In-place archiving on the same volume may consume additional space. No large cleanup can preserve immediate availability of every historical workflow without another accessible storage location.

Before any later cleanup, refresh the inventory, inspect Git status and active processes, and approve an exact path list. For any archive, quiesce writers, create a consistent off-volume copy with relative paths and hashes, verify checksums and test restoration before considering removal of any local copy. Keep frozen releases, source datasets, evidence, deployment files and uncommitted changes protected. Recheck release hashes, offline CPU and CUDA scoring, history access, representative research loaders and regressions after any approved change.
