# E9 packed-QAT export amendment

Completed sessions: 240 / 240.

This is a supplemental, inference-only export-format comparison. The original E5 QAT checkpoints, E5 predictions, and completed E9 records remain unchanged.

The amendment stores QAT weight tensors as signed INT8 initializers and retains the QAT scales, zero points, and DequantizeLinear graph. It does not retrain, recalibrate, or change activation quantization. The conversion report records numerical parity checks.

Per-session comparisons against the corresponding original QAT sessions are in `records/paired_export_comparison.csv`.
