# Reliability changes — 2026-11-11

*[نسخه فارسی](reliability.md)*

Training with `recordings(reviewed_only=True)` now requires `label_audit.csv`.
Run `python scripts/audit_labels.py` before training. Missing review statuses are
excluded; duplicate audit IDs and invalid statuses are rejected. The current
audited dataset still contains 126 reviewed nights from 104 people.

Missing or non-finite measurements produce `null` decisions rather than negative
decisions in the diagnosis panel. Oximetry indices require at least one valid
sample during predicted sleep. This is a minimum availability check, not a
validated signal-quality threshold.

Position-specific indices exclude epochs whose three existing position indicators
are all zero, missing, or contradictory. This works with existing caches and model
weights: the feature schema and model inputs have not changed. The existing
reviewed feature table has 194 such epochs across 30 nights. This check cannot
recover missing spans already filled during preprocessing.

JSON exports and CLI summaries encode non-finite numbers as `null` and use strict
JSON. Unbounded interval endpoints therefore also become `null`.

Run the synthetic regression checks with:

```bash
python -B -m unittest discover -s tests -p "test_reliability.py" -v
```

These changes fix behavior for missing data; they do not establish improved
predictive accuracy. Existing model weights and reported historical metrics are
unchanged. Any modeling experiment must report its cohort, folds and uncertainty
and must not reuse the old holdout as a fresh independent test.

Notebook 10's existing `diag_stage1_seed*.parquet` / `.json` caches predate the
position-mask fix. Recompute those stage-1 caches in a separate experiment cache
directory before evaluating the changed position-specific outputs. Previously
saved notebook outputs are historical, not results of this revision.

## Subject-weighting experiment

`python scripts/benchmark_weighting.py` reproduces the aggregate experiment in
`Mehrshad/results/11_weighting_experiment.json`. It uses the existing development
cohort (92 nights, 85 people, 51,980 scored-sleep epochs), five outer subject folds,
four inner folds, and 2,000 subject-bootstrap resamples. It is not an independent
test and does not evaluate the fully automatic sleep-staging pipeline.

Candidates weight each epoch by the inverse subject epoch count raised to 0,
0.5 or 1, normalized to mean one. Inner raw AHI MAE selects the candidate; each
candidate's log-linear calibration is fitted only on inner out-of-fold predictions.

| Measure | Existing baseline | Inner-selected weighting |
|---|---:|---:|
| AHI MAE (/h) | 6.9088 | 6.8239 |
| ICC | 0.95243 | 0.95258 |
| Severity accuracy | 86.96% | 85.87% |

MAE difference (selected minus baseline): -0.0849/h, paired 95% bootstrap interval
[-0.2061, +0.0308]. The interval includes zero and severity accuracy decreases.
Keep the existing final model. Fixed-weight candidate results are exploratory;
choosing the best after observing outer results would introduce selection bias.
Input/code hashes, package versions and seeds are saved with the result.
