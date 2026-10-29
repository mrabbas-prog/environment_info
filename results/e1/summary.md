# E1 compatibility gate summary

| model | S1_fp32_build | S2_fp32_onnx | S3_ptq_channel | S3_ptq_tensor | S4_qat_onnx |
|---|---|---|---|---|---|
| resnet18 | PASS | PASS | PASS | PASS | DEGRADED |
| mobilenet_v2 | PASS | PASS | PASS | PASS | DEGRADED |
| shufflenet_v2_x1_0 | PASS | PASS | DEGRADED | DEGRADED | DEGRADED |
| efficientnet_b0 | PASS | PASS | DEGRADED | DEGRADED | DEGRADED |

Status meanings: PASS, DEGRADED (runs but a check was below its heuristic threshold),
FAIL (exception, see failure_log.csv), SKIPPED (a prerequisite stage failed or the backend is unavailable).
