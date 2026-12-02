# PTQ and QAT quantization benchmark

This repository contains the code, locked protocols, and results for a CIFAR image-classification study of full-precision (FP32), post-training quantization (PTQ INT8), quantization-aware training (QAT INT8), and FP16 inference. It compares ResNet-18, MobileNetV2, ShuffleNetV2 x1.0, and EfficientNet-B0 on CIFAR-10 and CIFAR-100 using three training seeds.

The completed work is organized as E0–E10. The experiment plan and detailed status are in [README_experiments.md](README_experiments.md); the final paired analysis is in [results/e10/summary.md](results/e10/summary.md). E9's CPU latency and throughput results are in [results/e9/summary.md](results/e9/summary.md). The current manuscript draft is in [writing/manuscript_draft.md](writing/manuscript_draft.md).

## Main findings

- E9 completed 960 CPU benchmark sessions across 96 artifacts. A separate 240-session QAT export amendment stored QAT weights in INT8, reducing median artifact size from 12.34 MiB to 3.33 MiB without changing the checked logits. Under this CPU setup, packed QAT remained slower than matched FP32 at the median; this result is specific to the tested export, runtime, and processor. See [the amendment report](results/e9_qat_packed/report.md).
- E10 recomputed metrics from saved predictions and performed paired comparisons. Its confidence intervals condition on each trained checkpoint and do not represent variation across training seeds.
- Primary PTQ uses ONNX Runtime's reduced signed weight range `[-64, 64]`, while QAT uses the full configured INT8 interval `[-128, 127]`. Both are stored as INT8; this range difference means PTQ/QAT contrasts are not a pure training-method comparison.
- E10 is a post-hoc synthesis: individual experiment summaries had already reported test results before the combined analysis protocol was locked. E7a and E7b were report-only test sweeps. Eight E7b conditions remain excluded after resource-related calibration failures.
- Read the per-experiment summaries and limitations before interpreting pooled findings. E8 GPU timing is separate from E9 CPU measurements; accuracy and energy were not measured in E9.

## Repository map

```text
src/quantbench/       Experiment runners, shared data/model code, and analysis
experiments/          Experiment plan workbooks and protocol material
results/              Protocols, manifests, summaries, records, and local artifacts
writing/              Manuscript draft
data/                 Downloaded CIFAR data (local; not needed in Git)
tests/                Existing test suite
e*_*.py               Root-level command-line launchers
```

Most runs target Windows because the memory-limited experiment controllers use Windows Job Objects. GPU experiments also require a supported NVIDIA GPU and compatible CUDA, cuDNN, ONNX Runtime, and Microsoft Visual C++ runtime installations. The E9 CPU benchmark does not require CUDA.

## Environment setup

Use Python 3.11. The pinned environment used for the recorded experiments is Windows with PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, NumPy 2.0.1, ONNX 1.22.0, and ONNX Runtime 1.30.0. On a fresh Windows PowerShell session from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

The PyTorch wheel index in `requirements.txt` selects the CUDA 12.1 build. The CUDA toolkit, cuDNN, GPU driver, and Visual C++ runtime are system-level requirements and are not installed by pip. The recorded E8 GPU run used a separately configured Windows CUDA/cuDNN runtime; verify that ONNX Runtime actually loads `CUDAExecutionProvider` before running a new GPU experiment. CPU experiments and analysis can run without the E8 GPU setup.

The scripts download CIFAR data to `data/` when needed. Check available memory and disk space before starting training or conversions. Experiment protocols and manifests freeze inputs and code hashes; do not edit those inputs and then resume an already locked run. Consult the experiment-specific README or command-line `--help` before launching a lengthy run.

## Inspect completed work

From the repository root, use the Python environment where dependencies are installed:

```powershell
python e10_analyze.py --status
python e9_main_cpu.py --status
python e9_run_cpu.py --status
```

These commands inspect the recorded state. The E9 timing runner and E10 analysis can also write files; use their `--help` and the locked protocol documentation before requesting a run. Experiment summaries and manifests are under `results/e*/`.

## Data and generated artifacts

Datasets and regenerable model artifacts (checkpoints, ONNX files, prediction arrays, temporary files, and logs) are machine-local outputs and are excluded from new Git additions by `.gitignore`. Small reports, protocols, CSV/JSON records, manifests, and workbook plans are retained for review. Some model artifacts were already committed in the existing Git history; `.gitignore` does not remove previously tracked files.

## Reproducibility and scope

The authoritative settings, inputs, hashes, exclusions, and completion status are recorded in experiment protocols and completion manifests. The completed E10 synthesis covers the registered prediction sets, including degraded but runnable conditions; it explicitly excludes eight E7b resource failures. The separate CIFAR-32 scratch stem ablation is not part of the primary pretrained 224x224 comparison. See [README_experiments.md](README_experiments.md) and [results/e10/README.md](results/e10/README.md) for the full scope and caveats.

## License and citation

No license or citation metadata has been selected yet. Add the appropriate license and complete citation details before distributing the repository as a reusable software package or citing it as a formal publication.
