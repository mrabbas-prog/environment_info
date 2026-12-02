# E7b PTQ calibration algorithm comparison

**Status: partially complete.** All 24 registered conditions were attempted. Sixteen produced quantized evaluation results (12 PASS, 4 DEGRADED); eight Entropy/Percentile conditions failed from memory exhaustion after worker caps through 9 GiB. The eight failures are retained and excluded from performance comparisons.

All conditions use 128 training examples, per-channel S8 weights, U8 activations, `reduce_range=True`, and the same seed-2218 training-only subset for each dataset. Only the calibration method varies. Validation metrics determine support labels; test metrics are report-only.

## Outcomes by method

| Method | Attempted | Metrics obtained | PASS | DEGRADED | Resource-limited |
|---|---:|---:|---:|---:|---:|
| MinMax | 8 | 8 | 5 | 3 | 0 |
| Entropy | 8 | 4 | 3 | 1 | 4 |
| Percentile | 8 | 4 | 4 | 0 | 4 |

## Comparable three-method subset

All three methods have results for ResNet-18 and ShuffleNetV2 on both datasets (four matched model-dataset pairs per method). Summary metrics below use only these 12 conditions, so each method is compared on the same pairs. Test results remain report-only.

| Method | Conditions | PASS | DEGRADED | Mean validation accuracy loss (pp) | Mean test accuracy (report-only) |
|---|---:|---:|---:|---:|---:|
| MinMax | 4 | 3 | 1 | 0.860 | 82.96% |
| Entropy | 4 | 3 | 1 | 0.860 | 82.96% |
| Percentile | 4 | 4 | 0 | 0.640 | 82.97% |

MinMax also produced results for MobileNetV2 and EfficientNet-B0 on both datasets. Those four results are retained as standalone measurements; they are outside the matched three-method comparison because Entropy and Percentile could not be evaluated for those pairs.

## Resource-limited conditions

Entropy and Percentile for MobileNetV2 and EfficientNet-B0 on CIFAR-10 and CIFAR-100 failed during calibration with allocation errors at worker caps through 9 GiB. These are resource exclusions, not evidence of poor calibration quality.

Detailed run-level metrics: `records/e7b_summary.csv`. Paired predictions and successful conversion artifacts are under `runs/`. Retry/resource provenance is recorded in `retry_sessions.json` and `protocol_amendments.json`.
