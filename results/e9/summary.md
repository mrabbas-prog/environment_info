# E9 CPU benchmark results

Completed: 2026-11-26T19:31:37.474376+05:00

## Completion and integrity

All 960 planned independent sessions completed (96 artifacts × two thread settings × five repeats). There is one PASS row per session condition and no failed attempts. The latency file contains 96,000 samples (100 per session); stored session medians were checked against those samples. All five idle checks passed the frozen mean CPU threshold of 10%.

The full session, raw latency, and idle records are in `records/session_results.csv`, `records/latency_samples.csv`, and `records/idle_log.csv`.

## Pooled descriptive results

Each row pools 120 sessions (24 checkpoints × five repeats). Architectures differ, so use the matched ratios below for method comparisons. Latency and throughput IQRs, and model-specific results, are in `records/summary_by_condition.csv`.

| Artifact type | Threads | Batch-1 median ms (session p95 median) | Batch-32 throughput images/s | Artifact size MiB | Peak working set MiB |
|---|---:|---:|---:|---:|---:|
| fp32 | 1 | 10.213 (10.921) | 93.8 | 12.14 | 386.0 |
| fp32 | 6 | 3.538 (4.615) | 206.9 | 12.14 | 386.7 |
| ptq_int8 | 1 | 8.692 (9.314) | 130.8 | 3.64 | 176.8 |
| ptq_int8 | 6 | 3.204 (3.578) | 408.4 | 3.64 | 177.9 |
| qat_int8 | 1 | 13.863 (14.822) | 64.4 | 12.34 | 295.3 |
| qat_int8 | 6 | 4.074 (4.458) | 194.5 | 12.34 | 296.1 |
| fp16 | 1 | 12.009 (12.625) | 62.9 | 6.11 | 649.9 |
| fp16 | 6 | 4.325 (4.948) | 112.5 | 6.11 | 626.4 |

## Paired performance ratios versus FP32

Each ratio pairs method and FP32 by dataset, architecture, seed, thread setting, and repetition (120 pairs per row). Latency ratio below 1 means lower latency; throughput ratio above 1 means higher throughput. IQR is across paired session ratios; these are descriptive, not significance tests.

| Method | Threads | Pairs | Latency ratio median [Q1, Q3] | Throughput ratio median [Q1, Q3] |
|---|---:|---:|---:|---:|
| ptq_int8 | 1 | 120 | 0.843 [0.724, 0.881] | 1.394 [1.326, 1.654] |
| ptq_int8 | 6 | 120 | 0.835 [0.753, 1.056] | 1.878 [1.637, 2.601] |
| qat_int8 | 1 | 120 | 1.185 [0.981, 1.359] | 0.833 [0.718, 1.093] |
| qat_int8 | 6 | 120 | 1.781 [1.047, 2.001] | 0.723 [0.660, 1.155] |
| fp16 | 1 | 120 | 1.002 [0.998, 1.222] | 0.999 [0.787, 1.015] |
| fp16 | 6 | 120 | 1.003 [0.992, 1.341] | 1.000 [0.659, 1.084] |

Interpretation: PTQ INT8 shows the clearest pooled CPU efficiency gain. QAT INT8 is slower than paired FP32 at the median despite its INT8 representation. FP16 roughly matches FP32 median latency and throughput while reducing artifact file size. Variation across architectures remains substantial, so these pooled results do not apply uniformly to every model.

E9 did not measure accuracy or energy. E8 GPU latency is a separate result. For E10, use paired predictions and the E9 per-condition records; 960 sessions are not 960 independent model checkpoints.
