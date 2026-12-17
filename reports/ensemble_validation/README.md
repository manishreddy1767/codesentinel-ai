# GATv2 and Hybrid R-GCN on unseen validation projects

## Operating decision

Keep Hybrid as the single-model baseline. At a 5% target only logistic stacking met the pooled budget, with 199 true positives and 676 false positives. It missed 34 more positives than Hybrid and exceeded the cap in two folds. Its FPR ranged from 0.04% to 15.98%. Avoid promising a strict cap across new projects. No method met 1% overall. Hybrid led compliant methods at 10% and tied maximum score at 20%, without requiring a second model. These are exploratory comparisons. A final policy needs an independent audit.

## Design

14,876 validation functions across 41 projects include 445 positives. IDs, labels, splits and source projects were checked. No test data was used. Both frozen checkpoints were selected earlier on this validation set, limiting independence to the ensemble stage. No saved calibration outputs were reused.

Five stratified project folds use seed 42. For evaluation fold i, the next two cyclic folds select parameters and thresholds and the remaining two fit L2 logistic regression on raw probabilities. Each project contributes once to evaluation. GAT weight ranges from 0 to 1 by 0.05. OR and AND compare GAT divided by a ratio and Hybrid against a common cutoff using max and min respectively. Ratios span 0.25 to 4 on 41 geometric steps. Max always uses equal cutoffs. For each candidate, maximize tuning true positives within the integer FP budget, then minimize FP. Exact ties retain the first candidate. Scores equal to the cutoff count as positive. Fold policies are in [policies.json](policies.json).

## Results

All rates are percentages. Parentheses give 95% percentile intervals from 1,000 paired project bootstrap resamples of fixed out-of-fold predictions, seed 42. These omit refitting and model selection uncertainty. AP is pooled average precision for each target's continuous score. Fold-specific score scales can differ. Extra detections count vulnerable functions missed by GAT, Hybrid, or both respectively. The final column counts held-out folds exceeding the target. See [fold metrics](folds.csv), [all intervals and paired recall differences](summary.csv), [function decisions](decisions.csv) and [unique IDs](unique.csv).

## 1% tuning target

Method | FPR | Recall | Precision | F2 | AP | TN / FP / FN / TP | Extra vs G / H / both | Over / 5
---|---|---|---|---|---|---|---|---
gat | 1.43 (0.18–3.33) | 16.18 (0.62–31.25) | 25.81 (5.00–29.41) | 17.48 (0.76–28.54) | 19.51 (5.57–25.86) | 14224 / 207 / 373 / 72 | 0 / 40 / 0 | 2
hybrid | 1.57 (0.30–3.25) | 22.47 (11.64–28.79) | 30.67 (19.04–37.50) | 23.74 (13.02–28.50) | 23.68 (10.97–27.55) | 14205 / 226 / 345 / 100 | 68 / 0 / 0 | 2
max | 1.81 (0.30–3.88) | 27.19 (11.64–38.52) | 31.68 (19.01–37.43) | 27.98 (13.02–35.72) | 23.99 (11.79–28.17) | 14170 / 261 / 324 / 121 | 63 / 27 / 0 | 2
stack | 1.70 (0.12–4.15) | 22.47 (1.23–37.28) | 28.99 (13.04–32.65) | 23.53 (1.52–34.43) | 19.86 (5.98–27.27) | 14186 / 245 / 345 / 100 | 50 / 22 / 4 | 2
weighted | 1.81 (0.21–4.27) | 24.49 (5.16–39.87) | 29.46 (16.67–33.34) | 25.35 (6.11–36.22) | 23.39 (8.13–27.49) | 14170 / 261 / 336 / 109 | 57 / 25 / 5 | 2
or | 1.67 (0.27–3.61) | 23.82 (11.32–38.30) | 30.55 (20.00–37.50) | 24.92 (12.34–34.70) | 24.33 (10.91–28.77) | 14190 / 241 / 339 / 106 | 40 / 35 / 0 | 2
and | 1.40 (0.09–3.46) | 16.40 (1.07–31.95) | 26.55 (13.62–30.81) | 17.76 (1.32–29.07) | 14.38 (4.26–21.59) | 14229 / 202 / 372 / 73 | 5 / 39 / 3 | 2

## 5% tuning target

Method | FPR | Recall | Precision | F2 | AP | TN / FP / FN / TP | Extra vs G / H / both | Over / 5
---|---|---|---|---|---|---|---|---
gat | 5.89 (1.19–13.06) | 46.07 (3.17–71.86) | 19.43 (3.72–22.30) | 36.16 (3.31–49.08) | 19.51 (5.57–25.86) | 13581 / 850 / 240 / 205 | 0 / 24 / 0 | 2
hybrid | 5.40 (1.71–10.97) | 52.36 (22.55–70.59) | 23.02 (6.44–26.98) | 41.73 (18.28–51.40) | 23.68 (10.97–27.55) | 13652 / 779 / 212 / 233 | 52 / 0 / 0 | 2
max | 5.10 (1.62–10.41) | 49.89 (20.64–68.79) | 23.17 (6.76–26.95) | 40.54 (17.90–50.97) | 23.99 (11.79–28.17) | 13695 / 736 / 223 / 222 | 48 / 3 / 0 | 2
stack | 4.68 (1.11–10.18) | 44.72 (5.20–69.07) | 22.74 (4.76–26.46) | 37.48 (5.31–51.54) | 19.86 (5.98–27.27) | 13755 / 676 / 246 / 199 | 20 / 2 / 0 | 2
weighted | 5.32 (1.24–11.52) | 48.31 (5.94–75.00) | 21.87 (5.12–25.96) | 38.91 (6.34–52.63) | 20.94 (5.96–27.86) | 13663 / 768 / 230 / 215 | 22 / 12 / 0 | 2
or | 5.30 (1.45–11.08) | 50.79 (15.01–72.60) | 22.81 (6.43–26.46) | 40.78 (14.65–52.55) | 21.67 (8.01–26.02) | 13666 / 765 / 219 / 226 | 39 / 11 / 0 | 2
and | 5.33 (1.55–11.01) | 46.74 (10.31–69.00) | 21.29 (4.90–25.47) | 37.72 (10.00–50.44) | 21.17 (6.18–28.18) | 13662 / 769 / 237 / 208 | 26 / 1 / 0 | 2

## 10% tuning target

Method | FPR | Recall | Precision | F2 | AP | TN / FP / FN / TP | Extra vs G / H / both | Over / 5
---|---|---|---|---|---|---|---|---
gat | 10.09 (3.05–20.48) | 57.53 (12.31–84.58) | 14.95 (3.88–17.83) | 36.66 (9.98–47.54) | 19.51 (5.57–25.86) | 12975 / 1456 / 189 / 256 | 0 / 21 / 0 | 2
hybrid | 9.46 (3.87–17.29) | 63.37 (30.31–83.30) | 17.12 (3.92–21.50) | 41.14 (15.42–50.87) | 23.68 (10.97–27.55) | 13066 / 1365 / 163 / 282 | 47 / 0 / 0 | 3
max | 9.54 (3.89–17.44) | 63.15 (29.69–83.30) | 16.96 (3.91–21.24) | 40.88 (15.37–50.61) | 23.99 (11.79–28.17) | 13055 / 1376 / 164 / 281 | 46 / 0 / 0 | 3
stack | 9.33 (3.63–17.41) | 61.57 (25.45–83.10) | 16.91 (4.16–21.06) | 40.29 (15.56–50.74) | 19.86 (5.98–27.27) | 13085 / 1346 / 171 / 274 | 37 / 2 / 0 | 2
weighted | 10.06 (3.71–19.16) | 61.12 (20.79–85.24) | 15.78 (4.19–19.58) | 38.81 (14.38–49.65) | 20.84 (6.85–26.94) | 12979 / 1452 / 173 / 272 | 27 / 10 / 0 | 2
or | 10.91 (3.96–21.24) | 65.17 (30.83–85.83) | 15.55 (4.08–18.94) | 39.78 (16.00–47.72) | 21.28 (8.00–26.66) | 12856 / 1575 / 155 / 290 | 42 / 13 / 0 | 2
and | 9.69 (3.86–17.89) | 58.65 (19.93–82.00) | 15.72 (3.90–20.57) | 37.94 (13.29–49.71) | 21.44 (6.35–28.15) | 13032 / 1399 / 184 / 261 | 22 / 8 / 4 | 4

## 20% tuning target

Method | FPR | Recall | Precision | F2 | AP | TN / FP / FN / TP | Extra vs G / H / both | Over / 5
---|---|---|---|---|---|---|---|---
gat | 17.77 (8.84–30.31) | 68.99 (30.93–92.12) | 10.69 (2.46–13.91) | 33.00 (10.74–42.32) | 19.51 (5.57–25.86) | 11866 / 2565 / 138 / 307 | 0 / 10 / 0 | 2
hybrid | 18.26 (10.45–28.99) | 78.20 (55.69–92.55) | 11.67 (2.64–15.70) | 36.53 (11.70–45.00) | 23.68 (10.97–27.55) | 11796 / 2635 / 97 / 348 | 51 / 0 / 0 | 3
max | 18.07 (10.13–28.79) | 78.20 (55.37–92.43) | 11.78 (2.68–15.60) | 36.75 (11.84–44.86) | 23.99 (11.79–28.17) | 11824 / 2607 / 97 / 348 | 50 / 1 / 0 | 2
stack | 17.71 (9.80–28.46) | 77.08 (52.98–92.23) | 11.83 (2.73–15.77) | 36.65 (12.02–45.09) | 19.86 (5.98–27.27) | 11875 / 2556 / 102 / 343 | 43 / 3 / 0 | 2
weighted | 17.96 (10.28–28.63) | 77.75 (55.06–91.86) | 11.78 (2.61–15.69) | 36.67 (11.60–44.98) | 24.55 (7.39–27.73) | 11839 / 2592 / 99 / 346 | 49 / 0 / 0 | 3
or | 17.44 (9.73–27.69) | 77.75 (55.00–91.96) | 12.09 (2.71–15.89) | 37.26 (11.98–45.34) | 15.65 (6.57–22.41) | 11914 / 2517 / 99 / 346 | 49 / 0 / 0 | 2
and | 17.94 (10.06–28.86) | 72.81 (42.81–91.25) | 11.12 (2.58–15.34) | 34.52 (11.42–44.53) | 20.97 (6.00–28.09) | 11842 / 2589 / 121 / 324 | 27 / 0 / 0 | 3

## Verification and latency

Checkpoint and manifest SHA-256 matched prior records. The GAT CSV matched its prior digest. The Hybrid CSV digest is recorded for future checks. See [hashes](sha256.json). Six non-timing files reproduced byte for byte. All 140 serialized cutoffs reproduced tuning counts and respected tuning budgets. Five regression tests passed.

Run `python -m backend.ml.evaluation.validation_ensemble` from the repository root. Run `python -m pytest backend/tests/test_validation_ensemble.py --noconftest -q` for synthetic checks.

CPU microseconds per batch including input checks and decision, 50 warmups and 1,000 calls per size using the last fold's 20% policies. Excludes model forward passes, feature extraction, disk and GPU transfers.

Method | Batch | Median µs | p95 µs
---|---|---|---
gat | 1 | 4.80 | 5.70
gat | 1024 | 6.10 | 6.50
hybrid | 1 | 4.70 | 4.90
hybrid | 1024 | 6.10 | 6.70
max | 1 | 5.10 | 5.40
max | 1024 | 6.60 | 8.51
stack | 1 | 8.00 | 9.20
stack | 1024 | 14.20 | 14.90
weighted | 1 | 6.10 | 10.10
weighted | 1024 | 8.10 | 12.40
or | 1 | 5.70 | 8.70
or | 1024 | 7.90 | 8.50
and | 1 | 5.60 | 5.80
and | 1024 | 8.00 | 12.40
