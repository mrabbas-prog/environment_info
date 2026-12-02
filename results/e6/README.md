# E6 QAT budget sensitivity

**Status: complete and manifest-verified (8/8 runs; 4 PASS, 4 DEGRADED, 0 FAIL).** The 1/3/5/10-epoch budgets were run independently for ResNet-18/CIFAR-10 and EfficientNet-B0/CIFAR-100, all with seed 42 and the frozen E3 QAT recipe. Each budget started from its pair's same E2 checkpoint. E6 did not alter the frozen E5 one-epoch budget.

Checkpoint selection used converted ONNX validation accuracy within each budget. Each selected artifact was evaluated once on the official test set; test metrics were report-only. All artifacts reached 100% optimized quantized-kernel coverage. The four CIFAR-10/ResNet-18 runs passed the frozen validation gate. The four CIFAR-100/EfficientNet-B0 runs remained degraded, although validation accuracy improved with longer budgets. Paired validation/test logits against E5 are retained for E10.

| Pair | Budget | Selected epoch | Validation accuracy | Test accuracy | Training time | Status |
|---|---:|---:|---:|---:|---:|---|
| CIFAR-10 ResNet-18 | 1 | 1 | 95.76% | 95.57% | 309.5 s | PASS |
| CIFAR-10 ResNet-18 | 3 | 3 | 96.10% | 95.88% | 924.4 s | PASS |
| CIFAR-10 ResNet-18 | 5 | 5 | 96.18% | 95.81% | 1,547.1 s | PASS |
| CIFAR-10 ResNet-18 | 10 | 5 | 96.18% | 95.81% | 3,092.8 s | PASS |
| CIFAR-100 EfficientNet-B0 | 1 | 1 | 73.58% | 73.25% | 1,074.1 s | DEGRADED |
| CIFAR-100 EfficientNet-B0 | 3 | 3 | 79.00% | 79.37% | 3,210.4 s | DEGRADED |
| CIFAR-100 EfficientNet-B0 | 5 | 5 | 79.92% | 79.80% | 5,338.0 s | DEGRADED |
| CIFAR-100 EfficientNet-B0 | 10 | 8 | 81.24% | 80.64% | 10,749.7 s | DEGRADED |

- Frozen protocol: `protocol.json`
- Completion and output hashes: `completion_manifest.json`
- Run-level metrics: `records/e6_summary.csv`
- Full summary: `summary.md`
- Live status: `state.json`
