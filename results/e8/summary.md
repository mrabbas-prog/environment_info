# E8 FP16 evaluation results

**Status: complete, 24/24 conditions; 0 failures.** The completion manifest, all recorded hashes, run signatures, prediction dimensions, provider records, and paired CIFAR labels/example IDs were verified.

E8 converted the 24 paired E2 checkpoints to FP16 ONNX and evaluated them with ONNX Runtime 1.30.0 using CUDAExecutionProvider (CPU fallback registered). Each run used the fixed 5,000-example validation split and official 10,000-example test split. Test metrics are report-only. All 24 runs retained validation/test logits, labels, and example IDs.

Across the 24 paired runs, mean test accuracy was **86.67%**, mean macro-F1 was **0.8656**, and mean paired test accuracy change (E8 FP16 minus E2 FP32) was **-0.010 percentage points**. This is descriptive across the registered seeds; E8 adds no pass threshold.
GPU batch-1 median latency was recorded separately (30 warmups, 100 timed calls; includes output transfer); mean of the per-run medians was **2.470 ms**. These GPU measurements are not comparable to E9 CPU latency.

## Means across seeds

| Dataset | Architecture | Test accuracy | Test macro-F1 | Paired test delta vs E2 (pp) | FP16 size (MB) | GPU batch-1 median (ms) |
|---|---|---:|---:|---:|---:|---:|
| CIFAR-10 | EfficientNet-B0 | 96.76% | 0.9676 | +0.000 | 8.10 | 2.359 |
| CIFAR-10 | MobileNetV2 | 95.95% | 0.9595 | -0.010 | 4.49 | 1.874 |
| CIFAR-10 | ResNet-18 | 96.13% | 0.9613 | -0.007 | 22.37 | 2.069 |
| CIFAR-10 | ShuffleNetV2 | 93.95% | 0.9395 | -0.013 | 2.69 | 2.886 |
| CIFAR-100 | EfficientNet-B0 | 85.22% | 0.8524 | -0.043 | 8.33 | 2.494 |
| CIFAR-100 | MobileNetV2 | 81.66% | 0.8170 | -0.010 | 4.72 | 2.734 |
| CIFAR-100 | ResNet-18 | 82.50% | 0.8251 | +0.003 | 22.46 | 2.117 |
| CIFAR-100 | ShuffleNetV2 | 61.20% | 0.6020 | +0.003 | 2.87 | 3.227 |

## Run-level records

The 24 run-level rows, per-seed test and validation metrics, artifact sizes, paired prediction files, and GPU timing summaries are in [`records/e8_summary.csv`](records/e8_summary.csv). Artifacts and checksums are listed in `completion_manifest.json`. The locked settings and amendments are recorded in `protocol.json` and `protocol_amendments.json`.

## Next experiment

E8 artifacts are ready for E9-0 protocol lock and the E9 CPU benchmark. Keep E8 GPU timings separate from E9 CPU results.
