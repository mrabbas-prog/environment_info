# E9 QAT inference-export amendment

## Design

The original E5 QAT ONNX graphs stored constant weights as FP32 initializers followed by QuantizeLinear/DequantizeLinear nodes. This supplemental, inference-only conversion stores those same quantized weights as signed INT8 initializers and retains the learned scales, zero-points, DequantizeLinear operations, activation graph, and trained parameters. No retraining or recalibration was performed. Original E5 artifacts and E9 results were preserved.

All 24 converted artifacts matched their source model on a fixed 128-example CIFAR test-input parity check: maximum logit difference was 0 and top-1 agreement was 100%. This was an export-integrity check; no labels were used to select or tune a model.

The same E9 CPU runner settings were used for 240 sessions (24 artifacts × two thread settings × five rounds). QAT amendment sessions were collected on 2026-12-02, after the original E9 sessions; artifact, thread, and repetition IDs are matched, but the sessions were not interleaved in time. Treat latency comparisons as descriptive because machine background state may have changed between collection dates. The five-round idle gate was passed for every round; above-threshold samples were logged as waits.

## Paired CPU results

Latency ratios below 1 indicate lower latency; throughput ratios above 1 indicate higher throughput. Each ratio is computed within dataset, architecture, seed, thread count, and repetition, then summarized across 120 matched records per thread setting.

| Threads | Comparison | Batch-1 latency ratio, median [Q1, Q3] | Batch-32 throughput ratio, median [Q1, Q3] |
|---:|---|---:|---:|
| 1 | Packed QAT / FP32 | 1.288 [1.047, 1.425] | 0.799 [0.684, 1.071] |
| 1 | Packed QAT / original QAT export | 1.069 [1.063, 1.083] | 0.938 [0.928, 0.946] |
| 6 | Packed QAT / FP32 | 1.798 [1.089, 2.199] | 0.633 [0.563, 0.957] |
| 6 | Packed QAT / original QAT export | 1.015 [1.006, 1.031] | 0.884 [0.833, 0.921] |

Median ONNX file sizes across 24 matched model/dataset/seed artifacts were 12.34 MiB for the original QAT export, 3.33 MiB for packed QAT, and 12.14 MiB for FP32. Packing reduced median QAT artifact size by 73.0%.

## Interpretation and scope

Packing corrected the storage representation but did not improve CPU speed in this rebenchmark. Relative to the original QAT export, packed QAT had higher median batch-1 latency at both thread settings and lower median batch-32 throughput. Its file size was substantially smaller. This is an observation about this QAT conversion, ONNX Runtime CPU execution, and Intel Core i5-9500 setup; it does not establish that QAT is generally slower. The original E9 pooled QAT rows describe the uncompressed export and should not be used as the final QAT file-size result.

The PTQ references use signed INT8 weights with `reduce_range=True` (the recorded ONNX Runtime 1.30.0 qrange is [-64, 64]); QAT weights were configured for [-128, 127]. Both use one-byte INT8 storage. Therefore, PTQ-versus-QAT speed/size comparisons also differ in weight quantization range and are not a pure comparison of training methods.

This amendment is supplemental to the original frozen E9 and E10 records. The original E10 Pareto analysis uses the original QAT artifact sizes and timings; use this report and `records/packed_qat_vs_references.csv` for corrected QAT CPU size/performance comparisons. Accuracy analyses are unchanged because the packed graph preserved logits exactly in the parity check.

Raw sessions, 24,000 latency samples, conversion details, protocol, and completion hashes remain alongside this report.
