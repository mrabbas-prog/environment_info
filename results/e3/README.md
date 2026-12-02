# E3 results

Start with [summary.md](summary.md) and [selected_settings.json](selected_settings.json).

- `records/`: 68 original candidate outcomes, four corrective inference outcomes, and the failure log.
- `protocols/`: the completed pilot protocol and the registered QAT inference review, including execution amendments.
- `audits/`: validation/calibration indices, graph and checkpoint checks, and the cleanup receipt.
- `artifacts/<dataset>/<model>/seed_42/`: unique model files. `qat-lr*.onnx` are original exports; `qat-reference-lr*.onnx` are corrected inference exports. Each trained `.pt` checkpoint is stored once.
- `logs/`: the CPU and CUDA-comparison controller logs from the two distinct execution attempts.
- `history/`: unique pre-completion decisions and earlier integrity manifests. Historical manifests retain their original paths; the cleanup receipt maps them to the current layout.
- `completion_manifest.json`: current hashes and integrity history.

The Entropy and MinMax 512-image ResNet-18/CIFAR-10 exports were byte-identical. Their separate result rows retain their algorithm labels and share the MinMax artifact path.

Verify from the repository root with `python e3_finalize.py --verify`. The completed pilot command also verifies the frozen results without rerunning candidates.
