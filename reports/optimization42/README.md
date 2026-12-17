# Hybrid R-GCN optimization review

**Recommendation.** Keep the production checkpoint unchanged. Run a multi-seed replication of focal loss against weighted BCE before committing to another full training run. Focal detected six more positives in the pilot, but only one more under transferred thresholds. No arm kept transferred FPR under 5%. Small and medium functions account for most misses, while complex large functions account for most false alarms.

## Bounded pilot results

The validation subset contained 123 positives and 3,973 negatives. The first comparison maximizes empirical recall under a 5% FPR cap with tied scores kept together. AP is average precision. The full checkpoint and these one-pass models were evaluated on different cohorts and training budgets.

Method | TP / FP | Recall | Precision | F2 | AP | Unweighted BCE | TP ≤512 / >512 nodes
---|---:|---:|---:|---:|---:|---:|---:
Weighted BCE | 47 / 195 | 38.21% | 19.42% | 32.02% | 17.79% | 0.5557 | 4 / 43
Focal | 53 / 197 | 43.09% | 21.20% | 35.71% | 18.72% | 0.6136 | 6 / 47
Balanced BCE | 45 / 195 | 36.59% | 18.75% | 30.74% | 16.30% | 0.7053 | 12 / 33
Hard negatives | 50 / 188 | 40.65% | 21.01% | 34.25% | 18.55% | 0.5501 | 4 / 46

There were 75 positives up to 512 nodes and 48 larger ones. Balanced sampling gained eight smaller detections over weighted BCE but lost ten larger detections. Focal gained two and four respectively. Hard mining's three additional detections were in the larger group.

For transfer, each of five project folds received a threshold chosen on the other four. Intervals below are paired 95% percentile intervals on **pooled recall differences** versus weighted BCE in percentage points, resampling 39 projects 5,000 times with seed 42 and fixed pooled decisions. They omit training-seed and threshold-fitting uncertainty.

Method | Held-out recall | Held-out FPR | Pooled gain interval | Clipped / 64 | p95 norm | Peak MiB | Seconds
---|---:|---:|---:|---:|---:|---:|---:
Weighted BCE | 46.34% | 5.81% | Reference | 29 | 26.08 | 2,983 | 398
Focal | 47.15% | 5.74% | −16.70 to +12.07 | 11 | 15.26 | 2,983 | 420
Balanced BCE | 39.02% | 5.18% | −20.00 to +8.16 | 0 | 2.59 | 3,004 | 534
Hard negatives | 44.72% | 5.41% | −16.70 to +8.33 | 29 | 25.99 | 2,983 | 906*

*The hard-negative wall time includes a monitoring interruption. Exclude it from speed comparisons. All confidence intervals include zero. Higher transferred recall came with budget overruns. The lower focal clipping rate did not translate into lower validation BCE. [Metrics, gradient statistics and fingerprints](pilots.csv) · [Pilot scores](pilot_scores.csv)

## Priorities for the next experiment

Rank | Intervention | Recall evidence | Cost and trade-off
---:|---|---|---
1 | Replicate focal versus weighted BCE | +4.88 pp pooled, +0.81 pp transferred. Single-seed evidence | Low implementation cost, about 6% more elapsed time here. Monitor worse BCE.
2 | Test size-stratified sampling with natural class totals | Strong size association. Pure balancing gained 8 small detections but lost 2 overall. Stratified benefit unmeasured | Low preprocessing cost. Preserve per-epoch positive and negative totals and log performance by size.
3 | Compare hard mining against natural negatives | +2.44 pp pooled, −1.63 pp transferred. Lowest validation BCE | Small selection overhead, timing inconclusive. Avoid dropping all easy controls.
4 | Stage revised extraction and fallback evaluation | 349 additional training and 29 validation positives accessible. Detection gain unknown | High cache cost. Measure end-to-end coverage alongside matched classifier recall.
5 | Selectively expand input budgets | Retention improved on 9 token-limited and 8 graph-limited misses, overlapping groups. Detection gain unknown | Extra chunks, graph memory and cache rebuilds. Prefer selective changes.

For the next bounded run use the same original IDs, natural sampling and paired seeds 42, 43 and 44. Compare focal gamma 2 and weighted BCE using only the training ratio capped at 50. Retain the settings in the sampling section, two 128-wide R-GCN layers, mean pooling, 773 features and 34 directed relations. Keep 512 nodes, 2,048 edges and eight chunks initially. Monitor recall at 5% FPR, AP as tie-breaker, validation BCE, size-stratified recall and per-project FPR. Validate conservative thresholds on held-out projects. Defer full training until gains repeat and the operating budget holds. Never combine the full class ratio with balanced sampling.

## Validation errors

The original epoch 1 checkpoint at the inclusive cutoff 0.6477982401847839 produced 233 TP, 212 FN, 709 FP and 13,722 TN on 14,876 validation functions. Recall was 52.36%, precision 24.73%, F2 42.80%, average precision 23.68% and actual FPR 4.91%. This cutoff targets 5% FPR and differs from the F2 cutoff. Both checkpoint selection and threshold selection used validation. Treat these as development results.

[Explore errors by group and policy](explorer.html) · [Group counts](groups.csv) · [Function measurements](functions.csv) · [Size correlations](diagnostics.json)

### Project, length and graph size

Group | Missed / positives | False alarms / negatives | Recall | FPR
---|---:|---:|---:|---:
QEMU | 99 / 144 | 79 / 4,880 | 31.25% | 1.62%
ImageMagick | 72 / 210 | 341 / 2,409 | 65.71% | 14.16%
ImageMagick6 | 15 / 51 | 117 / 415 | 70.59% | 28.19%
1–10 lines | 7 / 15 | 6 / 5,040 | 53.33% | 0.12%
11–30 lines | 46 / 60 | 23 / 5,207 | 23.33% | 0.44%
31–60 lines | 53 / 65 | 36 / 2,066 | 18.46% | 1.74%
61–120 lines | 46 / 69 | 102 / 1,172 | 33.33% | 8.70%
121+ lines | 60 / 236 | 542 / 946 | 74.58% | 57.29%
Up to 512 nodes | 200 / 274 | 287 / 13,917 | 27.01% | 2.06%
513–1,024 nodes | 8 / 67 | 205 / 282 | 88.06% | 72.70%
1,025+ nodes | 4 / 104 | 217 / 232 | 96.15% | 93.53%

Median pre-pruning graph sizes were 170 nodes for misses versus 910 for detected positives, and 647 for false alarms versus 42 for true negatives. Corresponding median line counts were 60.5, 337, 249 and 15. QEMU contributed 98 misses on graphs up to 512 nodes. The ImageMagick projects accounted for 458 of 709 false alarms.

On negatives, Spearman correlation between pre-pruning node count and probability was 0.808 overall, 0.734 in QEMU, 0.873 in ImageMagick and 0.910 in ImageMagick6. Ranking by graph size alone reached 45.84% empirical recall under the same 5% FPR cap and 19.58% AP. Hybrid added 6.52 percentage points of recall. These associations cannot isolate a causal effect of graph size, model branch or training distribution.

### CWE and structure

CWE metadata | TP | FN | FP | TN
---|---:|---:|---:|---:
Unknown | 115 | 169 | 425 | 9,647
CWE-119 | 22 | 7 | 86 | 1,006
CWE-125 | 20 | 7 | 19 | 77
CWE-787 | 3 | 6 | 3 | 120
CWE-399 | 5 | 5 | 13 | 273
CWE-772 | 9 | 5 | 18 | 180
CWE-20 | 20 | 4 | 27 | 345
CWE-190 | 8 | 2 | 10 | 299

CWE-787 had 33.33% recall, but only nine positive examples. CWE metadata is missing for 284 of 445 positives. Negative-row CWEs describe dataset context and do not establish a vulnerability. The group export includes every observed category.

Overlapping pattern | Missed / positives | False alarms / negatives
---|---:|---:
Pointer syntax including declarations | 205 / 438 | 703 / 12,507
Indexed access | 106 / 293 | 542 / 3,745
At least five calls | 172 / 389 | 687 / 6,233
At least five if statements | 112 / 313 | 640 / 2,842
Loop | 119 / 319 | 591 / 3,511
Switch | 53 / 187 | 304 / 1,315
Preprocessor syntax | 19 / 103 | 147 / 657
Memory API text marker | 33 / 112 | 258 / 1,243
More than 50 retained DEF_USE edges | 106 / 302 | 639 / 2,240

Among negatives with at least five calls and comparable controls in the same project and coarse graph-size bin, 207 of 5,418 were flagged. Applying the rates of controls with fewer calls to the same group sizes predicts about 39. This limited comparison motivates testing complex negative examples. It cannot separate all effects of length and structure. The raw flow groups encode edge count plus one, and the explorer displays actual edge counts.

## Token and graph retention

Input loss | TP | FN | FP | TN
---|---:|---:|---:|---:
Neither | 71 | 192 | 246 | 13,579
Tokens alone | 3 | 8 | 41 | 51
Pruning alone | 2 | 1 | 13 | 25
Both | 157 | 11 | 409 | 67

Only 20 misses had either form of loss. Recovering every one without creating new errors would add 4.49 percentage points of recall. Conversely, 463 false positives had at least one form of loss. Under the earlier conservative nested policy, 217 of 278 misses still had neither problem.

**GraphCodeBERT.** All 747 truncation flags included token loss. The 19 truncated misses contained 2,911 fully lost and 119 partially visible node spans, which can overlap. Re-aligning those graphs at 12 chunks instead of eight, keeping 512 positions and overlap 128, cleared truncation on nine at a cost of 61 additional chunks. Ten remained truncated. Evaluate fixed-budget head and tail windows plus coverage of otherwise omitted return paths and data-flow endpoints. Use syntax alone for selection. Consider 12 chunks selectively.

**Graph pruning.** The pre-recovery extractor reproduced all 445 archived positive graphs exactly. Doubling limits cleared pruning on eight of the 12 pruned misses. [Per-function probe](pruning.csv)

Across 12 misses | Unpruned | 512 nodes / 2,048 edges | 1,024 nodes / 4,096 edges
---|---:|---:|---:
Nodes | 14,670 | 6,144 | 10,391
DEF_USE | 6,704 | 3,199 | 4,793
True and false branches | 1,496 | 638 | 1,188
AST links to CFG and DFG | 9,914 | 2,051 | 5,121
Return edges | 52 | 52 | 52

Prioritize both outcomes of control branches, definitions with their uses and AST anchors before isolated nodes. Even the larger budget lost nearly half the anchors. Neither probe used vulnerability-line annotations or measured recall after rescoring.

## Extraction coverage and model compatibility

The [recovery audit](../cpg_audit_v2/README.md) added 6,952 training functions including 349 positives and 691 validation functions including 29 positives. Training coverage rose from 83.52% to 87.37%, validation from 66.47% to 69.55%. No prior successes were lost. Changes covered newline terminals, declaration annotations, conditional compilation, pointer updates and callback reads. General alias tracking and build-specific macro expansion remain limitations.

Among 717 raw validation positives there were 233 detections, 212 classifier misses and 272 extraction exclusions. Counting excluded functions as undetected gives 32.50% end-to-end recall. The 29 newly accessible validation positives have no original classifier scores. Recovery still leaves 243 positives without graphs. Report abstentions and evaluate a separate fallback.

Rebuild graph-dependent features for 21,616 changed and 7,643 new functions in a separate versioned cache. Reuse the remaining 144,313 candidates only after fingerprint checks. The earlier audit confirmed the existing vocabulary, 34 relation IDs and 773-wide inputs are compatible. Score matched and recovered cohorts separately before adopting a new checkpoint.

## Weighting and sampling

The production history records exactly 146,887 / 4,166 = 35.25852 positive weight. The cap of 50 did not bind. Natural training shuffles without replacement and buckets by length. Validation preserves its natural distribution. The trainer averages unreduced per-function losses, scales by actual microbatch size over nominal accumulated size and corrects short windows before clipping. This divides the weighted sum by the function count. No double weighting was found.

Training prevalence rises from 0.53% at 1–32 nodes to 23.86% above 1,024 nodes. Positive examples account for 15.79% and 91.70% of nominal loss weights in those bins. These are weight shares, not measured gradient fractions. Only 21 pilot training negatives exceeded 512 nodes. No pilot training positives exceeded 1,024 nodes, whereas 30 validation positives did. [Cohort counts](cohorts.csv)

Each arm used a fresh Hybrid R-GCN initialized with local pretrained GraphCodeBERT, seed 42, 64 AdamW updates, BF16, LR 1e-5, linear schedule with 6% warmup, weight decay 0.01, clipping 10, dropout 0.2, microbatch four, accumulation eight, chunk microbatch four, activation checkpointing and zero loader workers. Validation contained 4,096 functions across 39 projects including 123 positives. The original archived graph pipeline was held fixed.

- Weighted BCE used the pilot training ratio 1,992 / 56 = 35.57143.
- Focal used gamma 2 and the same positive-only multiplier.
- Balanced sampling used unweighted BCE with two positives and two negatives per microbatch. The sampler cycled shuffled positives to fill 1,024 slots and drew 1,024 distinct negatives, yielding 1,080 distinct training functions.
- Online mining retained all positives and the highest-scoring half of each microbatch's negatives, rounded up. It rescaled retained negatives to preserve total negative weight. Ranking was local to at most four negatives.

The [runner](pilot_runner.py) changes criteria or sampling after trainer construction, so base options alone do not capture all arms. Training losses have different scales. Use common validation measures. Timing includes setup and validation of completed attempts and excludes the discarded focal attempt.

## Verification and reproduction

- Verified 165,929 archived graph IDs with source lines and labels. The training and validation sets have 630 and 41 projects respectively with no shared projects or IDs. The test split remained sealed.
- Verified checksums, source and graph fingerprints and decoded FP16 payloads for all 14,876 validation functions. Repeated cohort, function, group and pruning exports matched byte for byte.
- All 256 optimizer updates succeeded. No OOM retries, skipped batches or AMP skips. Natural-order arms had identical training batch lists. Balanced batches each had two positives. Checked loss weighting and gradients on synthetic examples.
- An earlier matched weighted BCE pilot reproduced 47 TP with 194 FP versus 195 FP here, and AP 17.81% versus 17.79%. One decision differed. GPU training was not bitwise reproducible.
- Best GATv2 and Hybrid SHA-256 matched [prior fingerprints](../ensemble_validation/sha256.json). No production checkpoints, original datasets or production caches were replaced.
- CUDA-enabled regression run passed 868 checks with 924 warnings. The earlier CPU-only run passed 847 and skipped 21 CUDA checks. Git whitespace checks passed with line-ending warnings.

Run the analyses from the repository root in the project environment. The archived pre-recovery extractor is required under artifacts/cpg_audit_v2/baseline. The local pilot runner reuses finished results and starts only missing arms. To reproduce the analysis without starting any pilots, use the commands below with the archived pilot outputs present.

```powershell
.venv\Scripts\python.exe -B reports/optimization42/cohorts.py
.venv\Scripts\python.exe -B reports/optimization42/audit.py
.venv\Scripts\python.exe -B reports/optimization42/pruning_probe.py
.venv\Scripts\python.exe -B reports/optimization42/diagnostics.py
.venv\Scripts\python.exe -B reports/optimization42/explorer.py
.venv\Scripts\python.exe -B reports/optimization42/verify_pilots.py
```
