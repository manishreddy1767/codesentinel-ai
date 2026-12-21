# M6.19.3 · Hybrid R-GCN v2 training report

**Retain epoch 2.** It detected 259 of 474 scored validation positives at 4.97% FPR. Across the original 717 positive functions, that gives **36.12% full-source recall**. V2 gained 16 net detections on the same functions as v1. Size bias remains severe, especially above 1,024 nodes.

## Selection and coverage

The seed-42 run trained on 158,005 aligned functions (4,515 positives). It used GraphCodeBERT with a two-layer R-GCN, mean pooling, natural sampling, focal γ=2 and positive weight 33.99557. AdamW used a 1e-5 peak learning rate, linear decay, 6% warmup, BF16, effective batch 32 and norm limit 10. Validation recall at 5% FPR determined checkpoint selection, with average precision (PR-AUC) breaking ties. Epochs 3–5 did not improve on epoch 2, triggering early stopping at patience 3. The log confirms restoration of epoch 2. The test split remained sealed.

[Best checkpoint](../../artifacts/checkpoints/primevul_v2/hybrid-rgcn/seed42-g2-w100/best_codebert.pt) · SHA-256 `080ec628089a2c636a23f824aeacae13de408c4d820ea4a7014c451a01015ba0`

| Epoch 2 rule | Probability ≥ | TP | FP | TN | FN | FPR | Recall | Precision | F2 | Full-source recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empirical 5% budget | 0.642432451248169 | 259 | 750 | 14,343 | 215 | 4.97% | 54.64% | 25.67% | 44.58% | 36.12% |
| Saved F2 threshold | 0.63 | 287 | 881 | 14,212 | 187 | 5.84% | 60.55% | 24.57% | 46.83% | 40.03% |

The saved F2 cutoff exceeds the FPR budget. All budgeted comparisons accept tied scores together and choose the highest cutoff attaining maximum recall within each cohort's cap. Cutoffs were selected on validation, so these are development estimates. FPR uses scored negatives only. The raw validation split contains 22,381 functions, of which 15,567 were scored. Positive coverage was 474/717 (66.11%). Full-source recall counts the 243 unscored positives as misses in addition to 215 scored misses. Even perfect ranking on this covered set would cap source recall at 66.11%.

## Learning and runtime

| Epoch | Train focal | Validation BCE | Recall @1% | @5% | @10% | PR-AUC | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | .2565 | .4129 | 15.82% | 52.11% | 69.62% | 23.95% | 3:57:18 |
| **2** | **.2147** | **.4443** | **21.31%** | **54.64%** | **71.73%** | **26.53%** | **2:48:01** |
| 3 | .1925 | .4042 | 20.25% | 54.43% | 71.10% | 26.46% | 2:51:30 |
| 4 | .1660 | .2926 | 19.20% | 50.63% | 68.57% | 25.20% | 2:49:57 |
| 5 | .1353 | .2383 | 17.72% | 46.62% | 65.82% | 23.00% | 2:50:14 |

Epoch 3 missed the best recall by one positive. By epoch 5, recall fell 8.02 percentage points from peak despite lower validation BCE. Training focal and validation BCE are different objectives. Lower BCE did not imply improved ranking at the target FPR.

Start 20 Dec 2026 13:03:19 IST, restoration 21 Dec 04:54:13 IST. Elapsed time was **15 h 50 m 54 s**, with 15 h 17 m across training timers including a roughly 50-minute Modern Standby gap during epoch 1. About 34 minutes remained for startup, validation and other overhead. RTX 4050 peak PyTorch allocation was 3,058 MiB. One-minute device samples peaked at 3,985 MiB used and 77°C.

| Epoch | Median norm | p95 | Maximum | Clipped / 4,938 |
|---|---:|---:|---:|---:|
| 1 | 4.01 | 23.34 | 425.41 | 844 (17.1%) |
| 2 | 2.79 | 20.31 | 196.72 | 598 (12.1%) |
| 3 | 2.69 | 24.80 | 319.06 | 660 (13.4%) |
| 4 | 2.78 | 36.36 | 1,251.10 | 767 (15.5%) |
| 5 | 2.93 | 41.31 | 1,263.77 | 834 (16.9%) |

All 24,690 updates completed with zero AMP skips, skipped batches or OOM retries. Recorded pre-clip norms were finite. The median stayed close to 3 after epoch 1 while p95 doubled from epoch 2 to 5. The later spikes warrant monitoring. These observations do not establish clipping as the cause of declining recall.

## Comparing pipelines at ≤5% FPR

| Checkpoint / graphs | Cohort | TP / FP | Recall | FPR | Precision | F2 | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| v1 / v1 | Matched | 233 / 709 | 52.36% | 4.91% | 24.73% | 42.80% | 23.68% |
| v1 / v2 | Matched | 235 / 719 | 52.81% | 4.98% | 24.63% | 42.98% | 23.69% |
| v2 / v2 | Matched | 249 / 714 | 55.96% | 4.95% | 25.86% | 45.39% | 26.36% |
| v1 / v2 | Expanded | 246 / 752 | 51.90% | 4.98% | 24.65% | 42.50% | 23.71% |
| v2 / v2 | Expanded | 259 / 750 | 54.64% | 4.97% | 25.67% | 44.58% | 26.53% |

The matched comparison uses 14,876 identical IDs with 445 positives. At independently fitted cutoffs (v1 0.6477982401847839, v2 0.6388352513313293), 225 detections were shared, 24 unique to v2 and 8 unique to v1. That is **+3.60 percentage points recall and +2.68 points PR-AUC**, with five additional false positives. On the same v2 graphs the retrained model gained 14 matched detections. The changes include training data and objective, so this comparison cannot isolate focal loss.

At the expanded v2 cutoff, 240 detections came from matched functions and 19 from 29 recovered positives (691 recovered functions, 67 false positives). The cutoff changed, so adding 19 to 249 would overstate performance. Original v1 full-source recall was 233/717 (32.50%). V2 gained 26 detections overall, or 3.63 percentage points.

## Size and project effects

All subgroup metrics use the global expanded cutoff. Size refers to original graph nodes before pruning.

| Nodes | Total | TP / positives | Recall | FP | FPR |
|---|---:|---:|---:|---:|---:|
| ≤32 | 5,682 | 10 / 19 | 52.63% | 10 | 0.18% |
| 33–128 | 6,498 | 26 / 99 | 26.26% | 41 | 0.64% |
| 129–256 | 1,729 | 15 / 74 | 20.27% | 63 | 3.81% |
| 257–512 | 898 | 28 / 95 | 29.47% | 130 | 16.19% |
| 513–1,024 | 380 | 65 / 72 | 90.28% | 244 | 79.22% |
| >1,024 | 380 | 115 / 115 | 100% | 262 | 98.87% |

Above 512 nodes, the model flagged 506 of 573 negatives, accounting for 67.5% of all false positives. Below or equal to 128 nodes it missed 82 of 118 positives. Evaluate size-conditioned errors before interpreting the large-function recall as a detection advantage.

| Project | Total | TP / positives | Recall | FP | FPR |
|---|---:|---:|---:|---:|---:|
| ImageMagick | 2,795 | 158 / 228 | 69.30% | 402 | 15.66% |
| QEMU | 5,096 | 48 / 146 | 32.88% | 86 | 1.74% |
| ImageMagick6 | 509 | 39 / 57 | 68.42% | 129 | 28.54% |
| Ruby | 751 | 1 / 8 | 12.50% | 6 | 0.81% |
| CPython | 527 | 1 / 5 | 20.00% | 10 | 1.92% |

The three largest positive cohorts contain 431 of 474 positives. QEMU alone contributed 98 misses. The ImageMagick projects contributed 531 of 750 false positives. The pooled budget does not control per-project FPR. Check transfer on held-out projects before adopting a threshold. Twelve of 41 projects had no positives and therefore undefined recall.

## Supporting files

[All epochs](epochs.csv) · [All projects](projects.csv) · [Sizes](sizes.csv) · [Recovery](coverage.csv) · [1%, 5%, 10% and 20% budgets](comparison.csv) · [Analysis script](generate.py)

Run `.venv\Scripts\python.exe -B -m reports.hybrid_v2_results.generate` from the repository root to rebuild the tables. The script checks validation membership, ID uniqueness, labels, manifest identity, historical metrics and subgroup totals. CSV rates use fractions. In epochs.csv the unprefixed metrics use the 5% policy and valid_recall uses the trainer's F2 threshold.
