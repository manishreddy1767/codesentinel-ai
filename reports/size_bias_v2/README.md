# Hybrid R-GCN size bias on PrimeVul v2

## Existing checkpoint on all aligned validation functions

The highest recall occurs where the model also flags almost every negative. Above 1,024 original graph nodes it catches 111 of 115 positives but flags 243 of 265 negatives. Functions above 512 nodes account for **462 of 752 false positives** despite representing only 573 of 15,093 negatives. The largest group has within-group ROC-AUC 0.583. High recall there is weak evidence of discrimination.

The existing checkpoint was previously selected on validation data and scored on expanded v2 graphs. These are development estimates. Training and validation projects are disjoint. All 15,567 validation functions are included, with 474 positives. The size logistic regression uses only 158,005 training functions (4,515 positives) to fit standardized log-transformed counts of original nodes, retained nodes, edges, bytes and lines. Single-variable baselines rank by the raw count.

| Score | Recall at ≤5% FPR | PR-AUC (AP) | ROC-AUC | Transferred recall / FPR |
|---|---:|---:|---:|---:|
| Hybrid | 51.90% | 23.71% | .891 | 55.70% / 5.49% |
| Size logistic | 45.99% | 18.95% | .858 | 50.21% / 5.78% |
| Original nodes | 45.57% | 19.15% | .858 | See [metrics](performance.csv) |

Line count alone reaches 45.15% recall and chunk count reaches 43.67%. Pooled thresholds maximize empirical recall within the budget, accepting tied scores together. The Hybrid cutoff is 0.6548947095870972 for this diagnostic. For transfer, each of five folds holds out entire validation projects and applies a threshold chosen on the other four folds. The Hybrid fold FPR ranges from 1.19% to 18.66%. Transferred recall therefore cannot be interpreted as recall at a guaranteed 5% FPR. See [folds](folds.csv) and [scores](baselines.csv).

| Original nodes | Positives / total | TP | FP | Recall | FPR |
|---|---:|---:|---:|---:|---:|
| ≤32 | 19 / 5,682 | 8 | 8 | 42.11% | 0.14% |
| 33–128 | 99 / 6,498 | 26 | 40 | 26.26% | 0.63% |
| 129–256 | 74 / 1,729 | 14 | 72 | 18.92% | 4.35% |
| 257–512 | 95 / 898 | 27 | 170 | 28.42% | 21.17% |
| 513–1,024 | 72 / 380 | 60 | 219 | 83.33% | 71.10% |
| >1,024 | 115 / 380 | 111 | 243 | 96.52% | 91.70% |

### How much ranking remains at equal size?

Spearman correlations of Hybrid scores with size remain strong within labels. Negative / positive correlations are .814 / .553 for original nodes, .813 / .557 for edges, .799 / .546 for lines and .692 / .528 for chunks. Among negatives the correlation with node count remains positive even within individual projects, including ImageMagick (.878), ImageMagick6 (.906) and QEMU (.739). See [correlations](correlation.csv) and [by project](project_correlations.csv).

Seed 42 matching pairs each eligible positive with one negative without replacement within exact keys. Win rates credit half for ties. ROC-AUC compares all positives against all negatives in the resulting cohort. Only the win rate restricts comparisons to the matched pairs. These 50% prevalence cohorts change the eligible population, so AP cannot be compared with natural validation AP.

| Exact keys | Pairs | Hybrid win | Size logistic win | Hybrid ROC-AUC |
|---|---:|---:|---:|---:|
| Nodes | 364 | 63.46% | 51.79% | .622 |
| Project, nodes | 286 | 62.59% | 50.00% | .635 |
| Project, lines | 340 | 59.41% | 51.91% | .621 |
| Project, nodes, lines | 151 | 61.26% | 41.39% | .647 |

Node count itself ties every pair matched on nodes. The Hybrid retains some ranking ability at fixed size and project. The difference from pooled AUC cannot be assigned entirely to a causal size effect. See [matched results](matched.csv).

## Five bounded pilots

The natural mean run is the shared control. Each run starts with pretrained GraphCodeBERT and fresh graph and fusion weights. All common initial parameters and the three pooling runs' batch orders matched by hash. Each pilot used one pass over 2,048 functions, the same 59 positives, and 64 successful updates. Seed 42, BF16, AdamW at 1e-5, 6% warmup, weight decay .01, clipping at 10, weighted BCE (positive weight 1,989/59), microbatch 4 and accumulation 8 were fixed. Only graph pooling varies in the first three rows. Normalization means parameter-free LayerNorm after graph mean. Attention learns a per-graph softmax over nodes.

The common validation sample preserves natural prevalence to the nearest function (125/4,096, 3.052%, versus 3.045% overall). It covers 39 projects. Small, medium and large groups use original node counts ≤128, 129–512 and >512 with 31, 45 and 49 positives respectively. Each row uses one pooled cutoff across all groups. Percentages below use AP for PR-AUC.

| Pool / negatives | TP / FP | Recall | FPR | Small recall | Medium recall | Large recall | AP | Transfer recall / FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean / natural | 56 / 198 | 44.8 | 4.99 | 0 | 20.0 | 95.9 | 17.87 | 48.8 / 6.32 |
| Attention / natural | 57 / 189 | 45.6 | 4.76 | 0 | 20.0 | 98.0 | 18.32 | 48.0 / 6.22 |
| Normalized / natural | 55 / 184 | 44.0 | 4.63 | 0 | 15.6 | 98.0 | 18.32 | 46.4 / 5.72 |
| Mean / size-stratified | 13 / 197 | 10.4 | 4.96 | 0 | 0 | 26.5 | 6.21 | 10.4 / 4.46 |
| Mean / size-matched hard | 18 / 193 | 14.4 | 4.86 | 0 | 0 | 36.7 | 6.58 | 20.8 / 6.27 |

| Run | Training seconds | Validation seconds | Peak allocated MiB | Clipped updates | Node Spearman negative / positive |
|---|---:|---:|---:|---:|---:|
| Mean | 175.2 | 130.6 | 2,963 | 24 | .727 / .933 |
| Attention | 129.2 | 92.0 | 2,963 | 25 | .744 / .941 |
| Normalized | 128.1 | 86.1 | 2,963 | 37 | .741 / .934 |
| Stratified | 251.5 | 92.6 | 3,069 | 35 | .164 / .792 |
| Hard | 293.5 | 90.5 | 3,072 | 26 | .149 / .712 |

Hard mining adds 132.2 seconds to score candidates using the shared mean run, recorded in mean.json. A standalone mining workflow also needs the scorer. These are single sequential RTX 4050 timings. Run order and cache warming could explain some of the differences, especially the slower first validation.

The two sampling controls use a separate training-only pool of 3,978 negatives unseen by the mean scorer. Each draws half of each size bin, randomly or by highest score, with quotas 169, 708, 506, 371, 168 and 67 proportional to positive counts. Matching is by bin. The stratified and hard runs moved small-function false positives from 7 to 160 and 147, respectively, without detecting any small positives. Lower correlation alone is a poor selection criterion.

Paired 95% percentile intervals for recall differences in percentage points use 5,000 project resamples with pooled decisions fixed. Against mean, attention spans 0 to +8.7, normalized −3.6 to +7.4, stratified −50.6 to 0 and hard −47.6 to 0. Hard versus stratified spans −9.2 to +10.6. All include zero. They omit training-seed and threshold-fitting uncertainty. The one additional attention detection in aggregate came from the large group, where FPR rose from 82.7% to 87.3%.

See [pilot metrics and costs](pilot_summary.csv), [six size groups](pilot_groups.csv), [transfer folds](pilot_folds.csv), [sampling counts](sampling.csv), [correlations](pilot_correlation.csv) and [matched diagnostics](pilot_matched.csv).

## Where the existing checkpoint gets its size signal

On the same 4,096 validation functions, the mean logit for large negatives exceeded that for small negatives by 3.315. Decomposing the linear fusion head gives **2.912 from text (87.8%) and 0.403 from the graph (12.2%)**. These are shares of this specific logit difference. Both branches track node count strongly among negatives (Spearman .797 and .863). Recombining in FP32 differed from BF16 production logits by a median absolute .0026. The checkpoint hash matched before and after.

| Frozen intervention | Large minus small negative logit |
|---|---:|
| First text chunk only | 1.813 |
| Zero graph span length | 3.217 |
| Zero graph degrees | 3.298 |
| Zero graph depth | 3.318 |
| Zero all structural features | 3.154 |
| Zero graph semantic features | 3.278 |
| Fix graph vector norm to √128 | 3.466 |

The largest measured sensitivity involves text beyond the first chunk. This intervention changes content and chunk coverage together, so it cannot isolate chunk count. Span length contributes modestly. Graph vector magnitude alone cannot explain the gap. Masking changes the input distribution and the effects need not add. See [interventions](probe.csv) and [per-function contributions](probe_scores.csv).

## Decision and reproduction

Keep natural sampling and mean pooling as the reference. None of the alternatives recovered small positives. Prioritize a controlled text-context experiment holding content coverage fixed across chunking strategies. Track small-function recall and large-negative FPR alongside overall AP and project-held-out FPR before adopting a change.

From the repository root with the existing v2 caches, local model weights and seed-42 checkpoint, set PYTHONHASHSEED to 42 and run the following modules in order with the project Python environment. The pilot resumes completed arms from local JSON files. Use a fresh output copy for independent reruns.

```powershell
$env:PYTHONHASHSEED='42'
.venv\Scripts\python.exe -B -m reports.size_bias_v2.prepare
.venv\Scripts\python.exe -B -m reports.size_bias_v2.audit
.venv\Scripts\python.exe -B -m reports.size_bias_v2.pilot
.venv\Scripts\python.exe -B -m reports.size_bias_v2.compare
.venv\Scripts\python.exe -B -m reports.size_bias_v2.probe
```

All 47 targeted tests passed. No test split was used and no production weights were updated.
