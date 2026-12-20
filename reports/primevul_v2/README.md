# PrimeVul v2 development dataset and checkpoint evaluation

Both original best checkpoints ran in evaluation mode with BF16 autocast. No training, test inputs or test metrics were used. V2 is a separate store at `artifacts/primevul_v2`. The underlying shard and embedding formats remain compatible with v1.

## Checkpoint results

The first table freezes each model’s original validation cutoff for the 5% false-positive budget. Matched includes the same 14,876 IDs as the original cohort. Expanded adds the 691 recovered functions. Counts are functions. Source recall divides true positives by all 717 validation positives, treating extraction exclusions as undetected.

Model | Cohort | TP | FP | TN | FN | Recall | Precision | F2 | AP | FPR | Source recall
---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:
GATv2 | v1 | 201 | 714 | 13717 | 244 | 45.17% | 21.97% | 37.29% | 19.51% | 4.95% | 28.03%
GATv2 | matched | 197 | 706 | 13725 | 248 | 44.27% | 21.82% | 36.71% | 19.49% | 4.89% | 27.48%
GATv2 | expanded | 214 | 771 | 14322 | 260 | 45.15% | 21.73% | 37.14% | 19.27% | 5.11% | 29.85%
GATv2 | recovered | 17 | 65 | 597 | 12 | 58.62% | 20.73% | 42.93% | 18.55% | 9.82% | —
Hybrid R-GCN | v1 | 233 | 709 | 13722 | 212 | 52.36% | 24.73% | 42.80% | 23.68% | 4.91% | 32.50%
Hybrid R-GCN | matched | 235 | 719 | 13712 | 210 | 52.81% | 24.63% | 42.98% | 23.69% | 4.98% | 32.78%
Hybrid R-GCN | expanded | 250 | 783 | 14310 | 224 | 52.74% | 24.20% | 42.68% | 23.71% | 5.19% | 34.87%
Hybrid R-GCN | recovered | 15 | 64 | 598 | 14 | 51.72% | 18.99% | 38.46% | 25.78% | 9.67% | —

GATv2 used probability ≥ 0.4315841495990753 and Hybrid R-GCN ≥ 0.6477982401847839. Relative to v1, GATv2 lost four matched detections and gained 17 recovered detections. Hybrid gained two matched detections and 15 recovered detections. Small changes on matched functions can also reflect BF16 rounding and batch composition. Both expanded false-positive rates exceed 5%.

### Empirical validation operating points

For comparison, the following thresholds maximize recall within each cohort’s measured budget with ties kept together, preferring fewer false positives. These descriptive thresholds were chosen on validation, so their FPR on new projects is unknown. Original weights and saved thresholds were left intact.

Model | Cohort | Recall at 1% | Recall at 5% | Recall at 10% | Recall at 20% | 5% cutoff | Actual FPR | Source recall at 5%
---|---|---:|---:|---:|---:|---:|---:|---:
GATv2 | matched | 13.03% | 44.27% | 60.22% | 75.06% | 0.4315841495990753 | 4.89% | 27.48%
GATv2 | expanded | 11.81% | 44.09% | 59.92% | 76.16% | 0.43854472041130066 | 4.97% | 29.15%
Hybrid R-GCN | matched | 14.61% | 52.81% | 69.21% | 82.47% | 0.6477982401847839 | 4.98% | 32.78%
Hybrid R-GCN | expanded | 14.77% | 51.90% | 68.57% | 83.12% | 0.6548947095870972 | 4.98% | 34.31%

[Full metrics and confusion counts](metrics.csv) · [GATv2 predictions](gatv2.csv) · [Hybrid predictions](hybrid-rgcn.csv)

## Split integrity and coverage

Split | Source | Included | Negative | Positive | Excluded | Coverage | Projects | Exact reuse | Changed | Recovered
---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:
train | 180,849 | 158,005 | 153,490 | 4,515 | 22,844 | 87.37% | 630 | 131,421 | 19,632 | 6,952
valid | 22,381 | 15,567 | 15,093 | 474 | 6,814 | 69.55% | 41 | 12,892 | 1,984 | 691

Project counts above include every source project. Of 630 training projects, 624 have retained graphs and six have only extraction failures. All 41 validation projects are represented. Verified project and ID isolation across all 203,230 raw records. Manifests follow source order with labels, old and new indices, source and graph SHA-256, and project membership. The resumed manifest build reproduced the original fingerprints. Validation still excludes 243 of the 717 raw positives. Source recall is therefore lower than conditional classifier recall.

## Cache migration and alignment

The v1 store was opened read-only. Exact hits required the source, graph, split, ID, model, tokenizer and configuration to match, plus valid token and embedding checksums. The audit rejoined copied entries against v1. Changed and new inputs received fresh tokenization and frozen GraphCodeBERT GPU inference using up to eight overlapping 512-position chunks, overlap 128, FP16 computation and FP32 mean pooling. Each block commits atomically. All FP16 tensors were checked for shape, finite values, and zero-valued vectors for unmatched nodes. Alignment counts and truncation masks were checked on fresh outputs. V2 keeps five structural columns separately in little-endian int32 and reconstructs 773-wide model features through the existing PyG loader.

Split | Nodes | Edges | Matched nodes | Alignment | Guided truncations | Pruned | DB GiB | GAT batches | Hybrid batches
---|---:|---:|---:|---:|---:|---:|---:|---:|---:
train | 12,680,052 | 19,269,786 | 11,556,895 | 91.14% | 2926 | 2642 | 19.802 | 9876 | 39502
valid | 1,548,796 | 2,283,763 | 1,315,404 | 84.93% | 830 | 760 | 2.410 | 993 | 3892

Alignment is the proportion of all retained nodes with visible tokens. Unmatched rows include synthetic CFG nodes. Graph edges are counted before adding reverse relations. Both budgeted batch plans were reconstructed twice and checked for complete, nonduplicated coverage. All graphs passed schema, span bounds, degree, relation and vocabulary checks.

Storage | GiB
---|---:
cpg | 2.473
features | 23.448
manifests | 0.050
Total | 25.970

Copied 144,313 exact hits (14.025 GiB embeddings and 0.638 GiB tokens). Generated 29,259 affected entries (6.497 GiB embeddings and 0.326 GiB tokens). These are payload sizes included in the physical totals, which also cover database indexes and standalone token exports. Free disk at verification was 190.081 GiB.

## Verification and reproduction

894 regression checks passed with CUDA enabled. Git whitespace checks passed with line-ending warnings. The first CPU-only pass skipped 23 CUDA checks. Best checkpoint SHA-256 values matched the archived references before and after scoring. Audit records contain fingerprints and timings. Timings reflect resumed, partly concurrent jobs and do not sum to elapsed wall time.

[Inventory](inventory.json) · [Training audit](train.audit.json) · [Validation audit](valid.audit.json) · [GATv2 verification](gatv2.json) · [Hybrid verification](hybrid-rgcn.json)

From the repository root, use the local virtual environment and run the following modules in sequence. Build and feature generation support resume. Verification and evaluation can also run independently on a finished split.

~~~powershell
.venv\Scripts\python.exe -B -m reports.primevul_v2.build
.venv\Scripts\python.exe -B -m reports.primevul_v2.structure
.venv\Scripts\python.exe -B -m reports.primevul_v2.features
.venv\Scripts\python.exe -B -m reports.primevul_v2.verify
.venv\Scripts\python.exe -B -m reports.primevul_v2.evaluate
.venv\Scripts\python.exe -B -m reports.primevul_v2.finish
.venv\Scripts\python.exe -B -m reports.primevul_v2.report
~~~
