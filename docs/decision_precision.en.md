# Decision precision and sleep-probability experiment — 2026-11-11

*[نسخه فارسی](decision_precision.md)*

## Rounding correction

Threshold decisions now use full-precision measurements; rounding is exclusively
for display and export. Previously, AHI 14.96 was displayed as 15 and triggered
the >=15 flag, although the severity class remained mild because it used the
unrounded value. Sleep efficiency and T90 had the same issue. REM/NREM and
supine/non-supine ratios are now also compared before rounding their components.

Outputs still display one decimal place. A displayed value can therefore equal a
cutoff without triggering the flag. The output `note` explains this. Model weights
are unchanged.

Two regression tests failed against the previous implementation and pass with the
fix; a third preserves exact-threshold behavior. Together with reliability and
sleep-aggregation checks, there are 13 tests:

```bash
python -B -m unittest discover -s tests -v
```

## Sleep-probability experiment design

Two fixed aggregation rules share the same predictions: current hard sleep based
on the most likely stage, and soft sleep using `1 - P(W)` to weight both expected
events and sleep duration. No rule selection or threshold tuning uses test data.

Both the stager and event-count model are retrained with aligned outer five-fold
subject splits. All nights of each held-out person, including titration nights,
are excluded from both models' training. Shared calibration is learned from four
inner training-only folds with scored sleep, matching the existing deployed
calibration procedure. YASA probabilities are input features; cached project
stager OOF predictions are not reused.

This is the existing development cohort, not a fresh independent test. As in
notebook 05, evaluation includes only diagnostic-night epochs with valid scored
stages. It does not establish performance across all recorded time or at a new
centre. Paired MAE differences use 2,000 subject-bootstrap resamples; severity
accuracy and sleep-duration error are also reported to assess tradeoffs.

## Result and decision

92 nights from 85 people were evaluated; both methods produced finite AHI for all nights.

| Measure | Hard sleep | Soft sleep |
|---|---:|---:|
| AHI MAE (/h) | 6.7680 | 6.7453 |
| ICC | 0.95473 | 0.95443 |
| Severity accuracy | 85.87% | 88.04% |
| Sleep-duration MAE (min) | 10.891 | 11.325 |
| Specificity at AHI >=15 | 69.57% | 73.91% |

Soft-minus-hard MAE is -0.0227/h, paired 95% bootstrap interval [-0.1191, +0.0787].
This does not establish an improvement in error. The severity gain is two more
correct nights and has not been replicated over other random splits. Keep soft
aggregation experimental; retain the existing production aggregation. These
results are not directly comparable to earlier notebook numbers or the scored-
sleep weighting experiment because the stager is retrained with aligned folds.

```bash
python scripts/benchmark_sleep_probability.py
```

Aggregate results, seeds, package versions and input hashes are recorded in
`Mehrshad/results/12_sleep_probability_experiment.json`. The recorded inference
source hash precedes the separate rounding correction; the staging functions used
in this experiment were unchanged by that correction.
