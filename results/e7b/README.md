# E7b PTQ calibration algorithm comparison

**Status: incomplete (12 PASS, 4 DEGRADED, 8 FAIL; 24/24 conditions have records).** Retries with worker caps from 4 through 9 GiB have not completed the same eight MobileNetV2 and EfficientNetB0 Entropy/Percentile conditions. On the latest 9 GiB run, MobileNetV2 failed while assembling a 588 MiB activation array, and EfficientNetB0 failed allocating additional ONNX Runtime buffers. E7a's validation-only ranking selected 128 calibration images and per-channel weights. E7b compares MinMax, Entropy, and Percentile using seed 42 checkpoints and the same first preregistered 128-image training-only draw (seed 2218) across all methods for each dataset. Only calibration method varies.

Fixed settings: 128 calibration images, per-channel S8 weights, U8 activations, `reduce_range=True`, 224x224 resolution, frozen E3 ONNX Runtime CPU provider and validation gates. Test results are report-only. All 24 conditions are registered before execution; E10 paired logits are retained.

The original run used one below-normal-priority worker at a time with a 4 GiB process cap and a 5 GiB available-RAM reserve. On this 16 GiB machine, the 9 GiB cap also failed; raising it further would require reducing the system reserve below 2 GiB. Do not repeat the 9 GiB command. The next safe route is a larger-memory machine, or a separately reviewed streaming histogram implementation that preserves the 128-image calibration set and is validated against the current ONNX Runtime calibration semantics. Retry history and prior outputs are retained.

## Run or resume E7b

Run from the repository root in PowerShell. Check the current status with:

```powershell
$python = 'C:\Users\ASUS\anaconda3\envs\quantenv\python.exe'
& $python e7b_main_ptq.py --status
& $python -c "import sys; sys.path.insert(0, 'src'); from quantbench.e3_pilot import _available_physical_memory_bytes, GIB; print(f'Available RAM: {_available_physical_memory_bytes()/GIB:.2f} GiB')"
```

The latest completion manifest is `complete_with_failures`; all 259 listed files pass hash verification. A retry must use a reviewed memory strategy and record its settings in `retry_sessions.json` and `protocol_amendments.json`.

- Frozen protocol: `protocol.json`
- E7a-selected calibration subset and provenance: `protocol.json` and `results/e7a/audits/calibration_subsets.json`
- Live state: `state.json`
- Controller log: `logs/controller.log`
- Results: `records/e7b_summary.csv`, `summary.md`, and paired outputs under `runs/`
