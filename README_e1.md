# E1 compatibility gate

## Run order
1. Install the pinned environment in `requirements.txt` (verified with Python 3.11.17 and CUDA 12.1).
2. `python e1_compat_gate.py --smoke-test`   (random weights, synthetic data, a few minutes on CPU)
3. Read `results/e1/summary.md` and `results/e1/env_report.json`. Fix anything that FAILED or was SKIPPED.
4. `python e1_compat_gate.py`                (CIFAR-10 download, ImageNet-pretrained weights, all four models)

Options worth knowing: `--models resnet18 efficientnet_b0`, `--resolution 224`, `--act-type s8`,
`--reduce-range`, `--ptq-granularities channel tensor`, `--cpu-only`, `--val-n 1000`.

## Outputs (results/e1/)
- `summary.md`          one row per model, one column per stage (PASS / DEGRADED / FAIL / SKIPPED)
- `compat_results.csv`  metrics for every stage
- `failure_log.csv`     exception type, message and traceback tail for every failure
- `env_report.json`     package versions, CPU model and ISA flags (null if unavailable), GPU, args
- `artifacts/<model>/`  the ONNX files (fp32, ptq_channel, ptq_tensor, qat_qdq)

## What each stage proves
| Stage | Passes when |
|---|---|
| S1 | The model builds, fine-tunes briefly and evaluates on the validation split |
| S2 | FP32 ONNX export is valid and ONNX Runtime reproduces PyTorch top-1 (agreement >= 0.99) |
| S3 | Static INT8 QDQ model builds and runs; >= 90% of Conv/Gemm nodes are quantized; >= 90% of optimized ORT Conv/Gemm kernels are quantized; top-1 agreement with FP32 >= 0.90 |
| S4 | QAT from the same S1 weights exports to ONNX QDQ; >= 90% of Conv/Gemm nodes and optimized ORT Conv/Gemm kernels are quantized; ORT agrees with the fake-quant model >= 0.90 |

The thresholds are heuristics set by the script, not scientific results. If you use them, state them in the paper.
`ort_quantized_kernels` vs `ort_fp32_kernels` shows what ONNX Runtime will actually execute. The gate requires at
least the configured `--min-quant-fraction` (default 90%) of these kernels to be quantized; if neither kind is
found, the stage is DEGRADED. `cpu_flags` values are `null` when the host platform cannot be probed.

## Rules the script follows
- Validation split only; the CIFAR test set is never loaded. Calibration images are stratified and come from the training partition.
- S4 starts from the same FP32 weights as S1 and S2/S3 (the same-checkpoint control).
- Failures are logged, never substituted. A DEGRADED or FAIL row is a result you report.
- Fine-tune and QAT budgets are tiny. Do not report these accuracies; E2 to E5 produce the real numbers.
