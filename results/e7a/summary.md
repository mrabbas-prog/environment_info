# E7a PTQ calibration size and granularity

Completed conditions: 240/240. Outcomes: {'PASS': 101, 'DEGRADED': 139, 'FAIL': 0}.

The fixed 240-condition sweep crosses eight model/dataset pairs, three calibration sizes, five independent stratified training-only draws per size, and per-tensor/per-channel weights. Each draw is reused across granularities and architectures for its dataset.

All configurations are preregistered. Validation metrics determine the support-gate labels; test metrics are report-only and do not select settings.

| Calibration size | Granularity | Completed | PASS | DEGRADED | FAIL | Mean validation accuracy loss (pp) | Mean test accuracy |
|---:|---|---:|---:|---:|---:|---:|---:|
| 128 | per-tensor | 40 | 10 | 30 | 0 | 34.537 | 52.64% |
| 128 | per-channel | 40 | 27 | 13 | 0 | 16.235 | 70.64% |
| 512 | per-tensor | 40 | 10 | 30 | 0 | 34.811 | 52.45% |
| 512 | per-channel | 40 | 24 | 16 | 0 | 18.464 | 68.40% |
| 2048 | per-tensor | 40 | 10 | 30 | 0 | 34.844 | 52.38% |
| 2048 | per-channel | 40 | 20 | 20 | 0 | 19.065 | 67.81% |

Detailed run-level metrics: `records/e7a_summary.csv`. Paired FP32/PTQ predictions and calibration index manifests are preserved under `runs/` and `audits/`.
