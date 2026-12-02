# E5 QAT and continued-FP32 control

**Status: complete, 48/48 runs; completion manifest verified.**

- 24 QAT runs: 6 PASS, 18 DEGRADED, 0 FAIL.
- 24 matched continued-FP32 controls: all completed.
- All converted QAT artifacts achieved 100% optimized quantized-kernel coverage. The 18 DEGRADED runs exceeded the frozen validation accuracy-loss threshold.
- Mean test accuracy: converted QAT 81.58%; continued-FP32 controls 86.18%; E2 reference 86.68%.
- Mean paired QAT-minus-control test difference: -4.59 percentage points; QAT was higher in 0/24 pairs.
- Mean fake-quant-to-converted validation accuracy gap: 2.62 percentage points.

Test results were not used for model selection or tuning. The paired logits, labels and example IDs are retained under `runs/` for E10. Inference evaluation time is not an E9 latency benchmark. Detailed methods and interpretation are in `summary.md`; run-level metrics are in `records/e5_summary.csv`.

Frozen protocol: `protocol.json`. Original resource safeguards and run history are retained. E6 remains unstarted and cannot retune E5's one-epoch budget.
