# Hybrid R-GCN v2 loss selection

**Use mean pooling, natural sampling and focal γ=2 with the full training negative-to-positive ratio for the next experiment.** This candidate maximized mean validation recall under the pooled 5% FPR constraint. Its advantage remains uncertain and the operating threshold requires separate calibration.

## Paired results

Each cell compares the original weighted BCE recipe with the selected focal recipe. Each run had its own pooled validation threshold. PR-AUC is average precision.

| Seed | Recall BCE → focal | AP BCE → focal | TP / FP BCE → focal | Clipped updates BCE → focal |
|---|---:|---:|---:|---:|
| 42 | 44.0 → 44.8% | 17.88 → 18.52% | 55 / 197 → 56 / 191 | 24 → 10 |
| 43 | 29.6 → 32.0% | 11.45 → 11.73% | 37 / 197 → 40 / 197 | 31 → 9 |
| 44 | 14.4 → 17.6% | 8.28 → 8.24% | 18 / 194 → 22 / 198 | 31 → 16 |

The paired recall change was **+2.13 percentage points** (95% CI −2.15 to +5.56), with AP **+0.29 points** (−0.36 to +1.17). Absolute recall intervals were 9.03–46.47% for BCE and 10.00–46.67% for focal. AP intervals were 3.16–20.78% and 3.31–21.23%. Variation across initializations dominates. Mean unweighted validation BCE worsened from .513 to .641.

## Sweep

| Loss | Weight | Recall % | FPR % | AP % | Mean p50 / p95 norm | Max norm | Clipped / 192 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BCE | 33.712 | 29.33 | 4.94 | 12.54 | 9.50 / 27.89 | 41.31 | 86 |
| Focal γ=1 | 33.712 | 30.40 | 4.76 | 12.71 | 8.07 / 22.69 | 39.72 | 60 |
| Focal γ=2 | 33.712 | 31.47 | 4.92 | 12.83 | 5.41 / 15.57 | 34.01 | 35 |
| Focal γ=1 | 16.856 | 29.07 | 4.83 | 12.50 | 5.30 / 14.17 | 22.22 | 29 |
| Focal γ=2 | 16.856 | 29.60 | 4.69 | 12.56 | 3.89 / 9.64 | 16.87 | 10 |

All 960 optimizer steps advanced the scheduler. No skipped batches, AMP skips, OOM retries or nonfinite norms occurred. Norms are measured before clipping at 10. Focal changes the scale of the objective, so smaller gradients alone do not establish better learning. Weight applies once to positives. Each loss term uses BCE times the class weight and for focal also the incorrect-class probability raised to γ, with a 1e-7 probability floor. The denominator is the actual number of functions in the update. Independent formula and uneven-window gradient tests verified this, including γ=0 equivalence.

## Controls and uncertainty

All 15 one-epoch pilots use the [same cohorts](cohorts.json), 2,048 train functions with 59 positives and 4,096 validation functions with 125 positives across 39 projects. Natural validation prevalence was preserved to the nearest function. Each seed starts from pretrained GraphCodeBERT and fresh R-GCN and fusion parameters. Initial weights, batch order, labels, IDs, cohort and prediction hashes were checked within seeds. The baseline recreates the saved production profile on the same small budget. No production checkpoint was fine-tuned. The earlier [pooling and sampling audit](README.md) found no clear pooling gain and a large recall loss with matched negatives. Keeping mean and natural sampling isolates the only supported candidate change. Interactions with other pooling or sampling methods remain untested.

The selection rule maximizes three-seed mean recall, breaking ties by AP. Scores tied at a cutoff are accepted together, with at most 198 false positives among 3,971 negatives. Percentile intervals use 2,000 paired draws resampling projects and seeds with replacement and recomputing thresholds and AP in each draw. These exploratory intervals use only three seeds and omit correction for sweep selection. Five-fold project-held-out threshold transfer yielded 33.60% recall at 5.78% FPR for BCE and 34.40% at 6.17% for focal. **Neither transferred policy met the budget.** Recalibrate on separate validation projects before deployment. Test data remained sealed.

## Proposed full run, preview only

The saved Hybrid profile uses BF16, AdamW at 1e-5, linear decay, 6% warmup, .01 weight decay, .2 dropout, two 128-wide graph layers, 773 inputs, 34 relations, reverse edges, microbatch 4 × accumulation 8, chunk microbatch 4, activation checkpointing, length buckets, zero workers and graph budgets of 4,096 nodes / 16,384 edges. Use seed 42, maximum 10 epochs and patience 3 on validation recall at 5% FPR. Full train weight is 153,490 / 4,515 = 33.99557.

Selected pilots averaged 135.83 s training and 92.04 s validating. Scaling by 158,005 / 2,048 and 15,567 / 4,096 respectively gives about **3.0 hours per epoch** or **30 hours for ten** before checkpoint I/O, thermal effects and early stopping. Peak PyTorch allocation was 2,979.45 MiB. Keep the 6 GB RTX 4050 available for CUDA overhead and larger batches. Full-run peak and throughput are estimates.

From the repository root, the following command starts a fresh job. Omit the final flag to preview. Only the preview was executed. It verified paths and argument parsing. The launcher requests a Windows sleep hold and refuses an existing output directory.

```powershell
.venv\Scripts\python.exe -B -m reports.size_bias_v2.v2_command --gamma 2 --weight-percent 100 --run
```

[Run metrics and exact cutoffs](loss_runs.csv) · [Means and paired intervals](loss_summary.csv) · [Pilot runner](loss_grid.py) · [Analysis](loss_results.py)

Reproduce with PYTHONHASHSEED=42 and the project interpreter using modules reports.size_bias_v2.loss_grid then reports.size_bias_v2.loss_results. Completed arms resume from their local JSON and CSV. The original best Hybrid checkpoint retained SHA-256 675d0e85272484707a822008b11f5b85985ae5e8e32e2612d2ffbeb410609254. CUDA-enabled targeted regression tests passed (88), including loss, pooling, batching, training and checkpoint recovery. Git whitespace checks passed.
