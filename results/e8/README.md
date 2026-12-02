# E8 FP16 evaluation

**Status: complete; 24/24 conditions, 0 failures.** All 24 FP16 artifacts evaluated successfully with CUDAExecutionProvider. Checks verified manifest and file hashes, result signatures, all paired prediction files, and CIFAR labels/example IDs. See [`summary.md`](summary.md) and [`records/e8_summary.csv`](records/e8_summary.csv) for results.

## Locked protocol

- Load each exact E2 best-validation FP32 checkpoint and export ONNX at 224x224, opset 17.
- Convert FP32 ONNX to FP16 with `onnxruntime.transformers.float16.convert_float_to_float16`, keeping graph inputs and outputs FP32.
- Evaluate with ONNX Runtime 1.30 CUDAExecutionProvider, with CPU fallback recorded. Evaluation batch size is 8.
- Use the same split-seed-42 5,000-example validation split and the official 10,000-example test split. Validation is for reporting; the fixed FP16 artifact is evaluated on test once, with test metrics report-only.
- Save FP16 validation/test logits with labels and example IDs for paired E10 analysis. Report accuracy, macro-F1, test delta against the matching E2 run, and FP16 artifact size. E8 does not add an accuracy pass threshold.
- Record a separate batch-1 GPU end-to-end timing condition: 30 warmups and 100 timed runs. Timings include copying outputs back to host and are not comparable with E9 CPU timings. CPU timing is deferred to E9.
- Runs are sequential and resumable by run ID. Failed runs remain recorded; use `--retry-failed` to retry them.

Protocol and 24 run registrations: `protocol.json`; protocol implementation amendments: `protocol_amendments.json`. State, run outputs, results summary, and completion manifest are stored under this directory.

## Status command

From the repository root in PowerShell:

```powershell
$python = 'C:\Users\ASUS\anaconda3\envs\quantenv\python.exe'
& $python e8_main_fp16.py --status
```

The run is complete. Use `--retry-failed` only if a future audit identifies a failed or invalid run record.
