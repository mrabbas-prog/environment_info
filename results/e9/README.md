# E9 CPU benchmark

E9-0 is complete. The frozen CPU protocol and artifact catalog are in `protocol.json`; the 96-row compatibility check is in `records/e9_0_smoke.csv`. All 96 candidates (24 matched checkpoints × FP32, PTQ INT8, QAT INT8, and FP16) loaded with ONNX Runtime's CPUExecutionProvider and returned finite logits with the expected class count. The timed runner smoke also passed batch-1 latency and batch-32 throughput paths on a representative FP32 artifact; its diagnostic is in `records/e9_runner_smoke.json` and is excluded from E9 measurements.

The locked E9 scope is complete: 960 timed sessions (96 artifacts × 2 thread settings × 5 independent sessions). Each session measured batch-1 latency and batch-32 throughput. Final results and paired analysis are in `summary.md` and `records/`; the E9 benchmark manifest is `benchmark_manifest.json`.

## E9-0 commands (PowerShell)

Run from the repository root:

```powershell
$python = 'C:\Users\ASUS\anaconda3\envs\quantenv\python.exe'
& $python e9_main_cpu.py --status
& $python e9_run_cpu.py --status
```

The protocol lock is immutable after smoke completion. Do not rerun `--prepare` or `--smoke-test` unless intentionally starting a new protocol revision.

The timed study is complete. To inspect its state, run `& $python e9_run_cpu.py --status`.

## Locked protocol summary

- Runtime: ONNX Runtime 1.30.0, CPUExecutionProvider only, sequential execution, graph optimization enabled.
- CPU: Intel Core i5-9500; thread conditions use one and six intra-op threads, with one inter-op thread.
- Inference input: float32 `[N, 3, 224, 224]`; preprocessing is excluded from timing.
- Batch-1 latency: 25 warmups and 100 timed calls; retain median and p95 for every session.
- Throughput: batch size 32; 3 warmup batches and 10 timed batches.
- Repeats: five independent sequential processes per artifact/thread pair; fixed randomized round order seed 9009.
- Memory: process peak working set, peak pagefile use, and private usage captured through Win32 `GetProcessMemoryInfo`.
- Idle policy: AC power, fixed power plan, 2-minute idle interval, and a 30-second system CPU baseline at or below 10% before each round.
- Accuracy and energy are not measured in E9. Existing E8 GPU latency remains a separate result.

The abandoned first smoke attempt is preserved at `results/e9_invalid_attempt_001/`; its rows contain a checker coding error and must not be interpreted as compatibility results. The valid manifest is `completion_manifest.json`.
