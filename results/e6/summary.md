# E6 QAT budget sensitivity

Completed runs: 8/8. Outcomes: {'PASS': 4, 'DEGRADED': 4, 'FAIL': 0}.

The four independent budgets (1, 3, 5, 10 epochs) start from the same seed-42 E2 checkpoint for each pair. Checkpoint selection uses converted ONNX validation accuracy; test outcomes do not select a budget.

| Pair | Epoch budget | Selected epoch | Validation accuracy | Test accuracy | Training seconds | Status |
|---|---:|---:|---:|---:|---:|---|
| CIFAR-10 ResNet-18 | 1 | 1 | 95.76% | 95.57% | 309.5 | PASS |
| CIFAR-10 ResNet-18 | 3 | 3 | 96.10% | 95.88% | 924.4 | PASS |
| CIFAR-10 ResNet-18 | 5 | 5 | 96.18% | 95.81% | 1547.1 | PASS |
| CIFAR-10 ResNet-18 | 10 | 5 | 96.18% | 95.81% | 3092.8 | PASS |
| CIFAR-100 EfficientNet-B0 | 1 | 1 | 73.58% | 73.25% | 1074.1 | DEGRADED |
| CIFAR-100 EfficientNet-B0 | 3 | 3 | 79.00% | 79.37% | 3210.4 | DEGRADED |
| CIFAR-100 EfficientNet-B0 | 5 | 5 | 79.92% | 79.80% | 5338.0 | DEGRADED |
| CIFAR-100 EfficientNet-B0 | 10 | 8 | 81.24% | 80.64% | 10749.7 | DEGRADED |

Every run stores validation/test predictions paired against the E5 one-epoch QAT artifact for E10. The test values report the preregistered budgets; they are not used to choose the best epoch budget.

Detailed results: `records/e6_summary.csv`.
