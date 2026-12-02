# E10 paired analysis

Status: complete.

## Data and exclusions

E10 recomputed test accuracy, macro-F1, and per-class metrics from the saved logits, labels, and original example IDs. Paired contrasts align by example ID and verify labels before testing. All registered E4/E5/E6/E7a/E7b/E8 inputs were hash-locked; E7a's 240 report-only configurations and all 16 runnable E7b configurations are included. The eight E7b calibration OOM failures have no test predictions and are excluded as resource-limited, not as quality failures.

The complete E7b exclusion list is in `records/e7b_exclusions.csv`. Degraded but runnable configurations remain included with their source status attached.

## Inference methods

Accuracy deltas are candidate minus reference in percentage points. The 95% intervals are pointwise paired bootstrap intervals (10,000 resamples) using the exact empirical distribution of paired correctness differences. Each test uses a two-sided exact McNemar test. Holm step-down adjusted p-values control family-wise error across the full registered comparison family; they are in `records/paired_comparisons.csv`. These per-checkpoint intervals condition on the trained model and do not capture seed uncertainty.

## Headline paired results

| Comparison family | n comparisons | Mean accuracy delta (pp) | Range (pp) | Holm significant at 0.05 |
|---|---:|---:|---:|---:|
| E4 PTQ vs FP32 | 24 | -16.703 | -73.650 to 0.100 | 17 |
| E5 QAT vs continued-FP32 control | 24 | -4.595 | -12.600 to -0.190 | 21 |
| E5 QAT vs original FP32 | 24 | -5.098 | -13.430 to -0.370 | 22 |
| E5 continued-FP32 vs original FP32 | 24 | -0.504 | -2.140 to 0.040 | 5 |
| E8 FP16 vs FP32 | 24 | -0.010 | -0.090 to 0.050 | 0 |
| E6 QAT epoch sensitivity vs E5 QAT | 8 | 3.191 | -0.080 to 8.640 | 3 |
| E7a report-only sweep vs FP32 | 240 | -26.054 | -86.800 to 0.130 | 171 |
| E7b runnable settings vs FP32 | 16 | -8.944 | -68.540 to 0.100 | 9 |
| E7b matched calibration-method tests | 12 | 0.007 | -0.070 to 0.080 | 0 |

E7a/E7b results are report-only exploratory sweeps; multiple-comparison correction does not remove any test-set exposure from those fixed sweeps.

## QAT cost and recovery

Across the 24 E5 pairs, QAT averaged 12.39 minutes of training versus 1.88 minutes for its continued-FP32 control, with mean QAT-minus-control test accuracy of -4.59 pp. E6 budgets longer than one epoch used an average 57.5 additional minutes and changed test accuracy by a mean 3.47 pp versus their paired one-epoch E6 run. These are observed training costs and report-only test outcomes, not a causal efficiency estimate. Full per-pair values, including selected epochs and gain per extra minute, are in `records/qat_cost_recovery.csv`. The 10-epoch E6 budget may spend time beyond its validation-selected checkpoint.

## Accuracy and CPU trade-offs

Per-class precision, recall, F1 and support are in `records/per_class_metrics.csv`. The E9 CPU Pareto table is in `records/pareto_tradeoffs.csv`; it combines per-checkpoint test accuracy with CPU batch-1 latency, batch-32 throughput, file size and peak working set. Pareto flags compare only the four matched primary artifacts within each dataset/model/seed/thread group. E8 CUDA latency is not included.

E10 consolidates experiments whose individual summaries and test metrics already existed before this combined analysis protocol was locked. Treat the inferential section as a post-hoc synthesis, not a preregistered confirmatory study. No new test outcomes were used to choose settings here. E7a/E7b remain exploratory report-only sweeps. E7b resource failures are explicit exclusions; the separate native-32 scratch ablation is outside the primary pretrained 224x224 comparison and no causal stem conclusion is drawn.
