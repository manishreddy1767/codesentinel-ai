# Nested validation of Hybrid R-GCN and logistic stacking

For a 5% false-positive budget, prefer the conservative Hybrid policy when limiting project-level breaches matters. Its final cutoff is 0.7786493301391602 inclusive. Stacking has higher observed recall under the conservative rule, but the paired 95% interval for Hybrid minus stacking spans −17.24 to +7.69 percentage points. Neither method guarantees project compliance.

## Protocol

14,876 validation functions, 445 positives, 41 projects. Five outer stratified project folds each hold out entire projects. Within the other projects, four inner folds produce cross-fitted logistic scores from raw GATv2 and Hybrid probabilities (L2, C=1). Hybrid probabilities are frozen. The stack is refitted on all outer development projects before scoring the held-out projects. Score scales may shift on refit. No prior calibration outputs or test records enter this run. Base checkpoint selection previously used validation, so these are development estimates.

Pooled selection constrains total inner FP. Robust selection constrains FP in every inner fold separately. Both maximize TP then minimize FP, retaining ties at the inclusive cutoff. A threshold of 2 means reject all. Matched budgets can produce different observed FPRs. No thresholds were adjusted on outer outcomes.

## Outer predictions

Rates in percent with paired 95% percentile intervals from 5,000 whole-project bootstrap draws (seed 42), conditional on fixed outer predictions. Precision is zero for empty predictions. Intervals exclude refitting uncertainty. Breaches count projects above the target out of 41. Small negative counts can give extreme project rates. See [project counts](projects.csv), [paired differences](hybrid_minus_stack.csv), [decisions](decisions.csv) and [summary](summary.csv).

Rule | Budget | Model | FPR | Recall | Precision | F2 | Breaches | Worst FPR
---|---|---|---|---|---|---|---|---
pooled | 1 | hybrid | 1.66 (0.23–3.78) | 25.39 (6.52–35.87) | 32.10 (15.55–37.67) | 26.50 (7.46–34.96) | 6 | 7.10
pooled | 1 | stack | 2.28 (0.13–5.64) | 29.89 (2.81–46.68) | 28.79 (15.79–32.53) | 29.66 (3.40–41.96) | 6 | 17.83
pooled | 5 | hybrid | 5.52 (1.45–11.72) | 55.51 (26.45–73.43) | 23.66 (8.67–27.90) | 43.73 (21.60–52.41) | 5 | 33.33
pooled | 5 | stack | 5.59 (1.43–11.87) | 55.06 (23.28–74.24) | 23.29 (8.94–26.82) | 43.26 (21.30–52.50) | 8 | 33.33
pooled | 10 | hybrid | 10.15 (4.38–18.69) | 68.54 (40.79–85.20) | 17.23 (4.17–21.10) | 42.96 (15.75–50.59) | 13 | 100.00
pooled | 10 | stack | 10.51 (4.49–19.48) | 70.56 (43.68–86.76) | 17.15 (4.75–20.75) | 43.48 (17.92–50.44) | 15 | 100.00
pooled | 20 | hybrid | 18.95 (11.82–29.31) | 81.57 (63.61–92.68) | 11.72 (2.87–15.15) | 37.21 (12.61–44.75) | 17 | 100.00
pooled | 20 | stack | 19.35 (11.62–30.48) | 81.80 (62.76–93.52) | 11.53 (2.85–14.92) | 36.87 (12.56–44.27) | 18 | 100.00
robust | 1 | hybrid | 0.77 (0.06–1.57) | 13.03 (4.39–14.45) | 34.32 (28.57–53.85) | 14.88 (5.37–16.29) | 3 | 2.99
robust | 1 | stack | 0.89 (0.06–2.18) | 12.36 (1.08–25.30) | 29.89 (20.00–33.85) | 14.00 (1.33–25.67) | 5 | 10.84
robust | 5 | hybrid | 2.75 (0.43–6.59) | 37.53 (13.33–54.74) | 29.61 (16.21–36.14) | 35.62 (13.76–46.47) | 2 | 12.29
robust | 5 | stack | 3.24 (0.37–7.80) | 40.22 (8.70–60.40) | 27.67 (11.76–31.19) | 36.88 (9.73–49.32) | 3 | 19.52
robust | 10 | hybrid | 4.71 (0.74–11.20) | 51.46 (21.88–73.10) | 25.19 (13.10–34.09) | 42.58 (19.82–52.29) | 3 | 20.34
robust | 10 | stack | 4.93 (0.84–11.51) | 53.26 (20.33–73.90) | 24.97 (12.08–31.12) | 43.42 (19.04–52.81) | 3 | 24.10
robust | 20 | hybrid | 9.76 (3.58–19.43) | 69.21 (39.13–87.17) | 17.94 (4.60–21.13) | 44.04 (15.94–50.51) | 5 | 100.00
robust | 20 | stack | 10.14 (4.35–18.93) | 71.01 (42.86–86.78) | 17.76 (4.54–20.44) | 44.39 (16.16–50.91) | 5 | 100.00

## Final validation-fitted policies

These cutoffs use all validation projects after outer evaluation. They have no independent performance estimate. Use the final entry of [policies.json](policies.json) for exact coefficients, thresholds and input order. Apply sigmoid to the linear stack score before thresholding. The file also records SHA-256 fingerprints, project assignments, package versions and outer policies.

Rule | Budget (%) | Model | Inclusive cutoff
---|---|---|---
pooled | 1 | hybrid | 0.804405927658081
pooled | 5 | hybrid | 0.6477982401847839
pooled | 10 | hybrid | 0.49356111884117126
pooled | 20 | hybrid | 0.2958398759365082
robust | 1 | hybrid | 0.851952850818634
robust | 5 | hybrid | 0.7786493301391602
robust | 10 | hybrid | 0.6918097138404846
robust | 20 | hybrid | 0.47706684470176697
pooled | 1 | stack | 0.2604187875394925
pooled | 5 | stack | 0.12707384979880498
pooled | 10 | stack | 0.05786623137672348
pooled | 20 | stack | 0.02083049848078567
robust | 1 | stack | 0.32567454237313914
robust | 5 | stack | 0.22540873094908662
robust | 10 | stack | 0.1512120923147294
robust | 20 | stack | 0.05165977182910798

Run `python -m backend.ml.evaluation.nested_thresholds` from the repository root. Run `python -m pytest --noconftest -q backend/tests/test_nested_thresholds.py backend/tests/test_validation_ensemble.py` for regression checks. All 11 passed. Two runs reproduced all five data files byte for byte.
