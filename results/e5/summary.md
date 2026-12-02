# E5 QAT and continued-FP32 control

Completed outcomes: 48/48. QAT outcomes: 6 PASS, 18 DEGRADED, 0 FAIL; all 24 continued-FP32 controls completed.

Frozen recipe: one extra epoch; QAT LR 0.0001, batch 16, SGD momentum 0.9, weight decay 0.0001, constant schedule. Tests were evaluated only after validation checkpoint selection.

## Aggregate test results

| Condition | Mean test accuracy | Mean test macro-F1 | Mean test accuracy change vs E2 |
|---|---:|---:|---:|
| QAT converted ONNX | 81.58% | 81.43% | -5.10 pp |
| Continued-FP32 control | 86.18% | 85.95% | -0.50 pp |
| E2 reference | 86.68% | n/a | n/a |

Across the 24 matched pairs, the mean QAT-minus-control test accuracy difference was -4.59 pp (median -4.01 pp); QAT exceeded its control in 0/24 pairs. These are descriptive results; inferential analysis and multiple-comparison handling remain for E10.

## QAT outcomes by dataset

| Dataset | QAT mean | Control mean | Paired QAT-control delta | PASS | DEGRADED |
|---|---:|---:|---:|---:|---:|
| cifar10 | 92.02% | 95.45% | -3.43 pp | 4 | 8 |
| cifar100 | 71.14% | 76.90% | -5.76 pp | 2 | 10 |

## QAT outcomes by architecture

| Architecture | QAT mean test accuracy | Mean paired delta vs control | PASS | DEGRADED |
|---|---:|---:|---:|---:|
| ResNet-18 | 88.27% | -0.80 pp | 5 | 1 |
| MobileNetV2 | 84.12% | -4.41 pp | 1 | 5 |
| ShuffleNetV2 | 70.25% | -6.33 pp | 0 | 6 |
| EfficientNet-B0 | 83.68% | -6.84 pp | 0 | 6 |

## Validation and conversion

All 24 converted QAT artifacts achieved 100% optimized quantized-kernel coverage. The 18 DEGRADED labels came from validation accuracy loss exceeding the frozen 2 pp threshold; test outcomes did not affect labels or selection.
The mean fake-quant-to-converted validation accuracy gap was 2.62 pp. This reinforces that reported QAT results use the converted ONNX artifact, not fake-quant model accuracy.

Paired validation/test logits, labels and original example IDs are retained in each QAT run folder for E10. E4/E5 inference evaluation times are not E9 latency measurements.

Detailed run-level results: `records/e5_summary.csv`. Completion hashes were verified against `completion_manifest.json`.
