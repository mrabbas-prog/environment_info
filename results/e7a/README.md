# E7a PTQ calibration size and granularity

**Status: complete and manifest-verified (240/240 conditions; 101 PASS, 139 DEGRADED, 0 FAIL).** The sweep crossed eight model/dataset pairs, calibration sizes 128/512/2,048, five independent stratified draws per size, and per-tensor/per-channel weights. Each draw came only from the training partition and was reused across granularities and architectures for its dataset.

E3's MinMax calibration, U8 activations, S8 weights, `reduce_range=True`, runtime and validation thresholds remained fixed. Test metrics were report-only. All six size/granularity groups achieved 100% optimized quantized-kernel coverage.

| Calibration images | Weight granularity | PASS | DEGRADED | Mean validation accuracy loss (pp) | Mean test accuracy (report-only) |
|---:|---|---:|---:|---:|---:|
| 128 | per-tensor | 10/40 | 30/40 | 34.537 | 52.64% |
| 128 | per-channel | 27/40 | 13/40 | 16.235 | 70.64% |
| 512 | per-tensor | 10/40 | 30/40 | 34.811 | 52.45% |
| 512 | per-channel | 24/40 | 16/40 | 18.464 | 68.40% |
| 2,048 | per-tensor | 10/40 | 30/40 | 34.843 | 52.38% |
| 2,048 | per-channel | 20/40 | 20/40 | 19.064 | 67.81% |

Using the preregistered validation-only ranking (number passing both support gates, then mean validation loss, then kernel coverage), E7a favors **128 calibration images with per-channel weights**. The kernel coverage was 100% in every group. This fixes E7b's size/granularity; use the first preregistered training-only draw (seed 2218) as the common calibration subset across MinMax, Entropy, and Percentile. Do not use test results to select among algorithms.

- Frozen protocol: `protocol.json`
- Completion and output hashes: `completion_manifest.json`
- Calibration subset indices: `audits/calibration_subsets.json`
- Run-level results: `records/e7a_summary.csv`
- Full summary: `summary.md`
- Paired FP32/PTQ predictions: `runs/`
