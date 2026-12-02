# Packed QAT inference-export supplement

This supplemental run addresses the original E5 QAT ONNX weight-storage format. It converts the 24 existing QAT graphs by storing each fixed QAT-quantized weight tensor in signed INT8 form, while keeping the learned quantization parameters and dequantization graph. It does not retrain or recalibrate.

The original E5 artifacts and E9/E10 records remain unchanged. The separate amendment protocol locks the converted artifacts and runner inputs. All 24 converted artifacts passed the recorded 128-example logit-parity check; all 240 benchmark sessions completed.

## Inspect and reproduce

From the repository root in the pinned Python environment:

```powershell
python e9_qat_rebenchmark.py --status
python e9_qat_packed_report.py
```

To reproduce this amendment from original E5 artifacts in a fresh working copy, prepare and inspect the new lock before running sessions:

```powershell
python e9_qat_rebenchmark.py --prepare
python e9_qat_rebenchmark.py --status
python e9_qat_rebenchmark.py --run --confirm-machine-ready
python e9_qat_packed_report.py
```

The `--run` command uses the original E9 idle-CPU gate, AC-power requirement, thread settings, warmups, repeats, and isolated session workers. Its progress and raw files are under this directory. The final report is [report.md](report.md), the conversion/parity log is `conversion_report.json`, and per-session paired comparisons are in `records/packed_qat_vs_references.csv`.
