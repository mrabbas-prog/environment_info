# PTQ vs QAT quantization benchmark

This project contains the compatibility gate and reproducible CIFAR baseline runner for the quantization experiments.

## Project layout

```text
src/quantbench/       Python package: compatibility gate and baseline training
experiments/          experiment plan and completed tracker snapshot
data/                 downloaded CIFAR datasets
results/              E0, E1, and E2 reports, checkpoints, and run artifacts
tests/                automated tests
```

Install the pinned environment with `python -m pip install -r requirements.txt`.
The original root-level commands remain supported:

```powershell
python e1_compat_gate.py --smoke-test
python train_baselines.py --all
```

For package-style commands, install the project in editable mode with
`python -m pip install -e . --no-deps`, then use `quantbench-e1` and `quantbench-e2`.

See [README_e1.md](./README_e1.md) for the compatibility gate and
[README_experiments.md](./README_experiments.md) for the experiment protocol and results.
