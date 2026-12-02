# E10 paired analysis

E10 is complete. `analysis_protocol.json` locks the 725 input source files and the statistical analysis choices. `summary.md` gives the main findings; `records/` contains per-run metrics, class metrics, all paired tests and adjusted p-values, QAT cost/recovery, the CPU Pareto table, and the eight E7b exclusions. `audit.json` records inventory and pairing checks. `completion_manifest.json` hashes the analysis outputs and code.

The analysis recomputed metrics from saved predictions and aligned every pair by original test example ID, requiring the labels to match. It includes 24 E4 PTQ contrasts, 72 E5 contrasts, 24 E8 FP16 contrasts, eight E6 budget contrasts, all 240 E7a report-only conditions, 16 runnable E7b conditions, and 12 pairwise tests across the four complete E7b calibration-method triples. The eight E7b memory failures remain explicit resource exclusions.

The confidence intervals are pointwise paired bootstrap intervals. McNemar p-values use exact two-sided tests and Holm correction across all 396 comparisons. The E7a/E7b configurations were report-only test sweeps. Since test results had already been summarized by the individual experiments before this combined protocol was locked, E10 is a post-hoc synthesis rather than a preregistered confirmatory study.

To inspect status or reproduce the locked analysis from the repository root:

```powershell
$python = 'C:\Users\ASUS\anaconda3\envs\quantenv\python.exe'
& $python e10_analyze.py --status
& $python e10_analyze.py --run
```

Accuracy and energy were not newly measured. E8 CUDA latency is kept out of E9 CPU trade-offs. The separate native-resolution CIFAR-32 scratch ablation is outside the primary pretrained 224x224 comparison.
