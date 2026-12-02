# Quantization experiments

The current completed tracker is `experiments/quantization_experiment_plan_e3_complete.xlsx`. Earlier workbooks are preserved as historical snapshots; `quantization_experiment_plan_frozen_thresholds.xlsx` supplied the preregistered E3 gates. The E0 hardware/software record is in `results/e0/env_report.json`.

Python implementations live in `src/quantbench/`; root-level Python files are compatibility launchers.

## Locked protocol

- ImageNet-pretrained torchvision models; resize CIFAR images to 224x224 and normalize with ImageNet statistics.
- CIFAR-10 and CIFAR-100, each split into 45,000 training, 5,000 validation, and 10,000 test examples. The train/validation split is stratified with fixed split seed 42.
- Training seeds: 42, 123, and 2026.
- FP32 baseline: SGD, momentum 0.9, batch size 128, 10 epochs. The runner currently uses learning rate 0.01, weight decay 0.0001, and cosine learning-rate decay.
- Select checkpoints by validation accuracy. Test metrics are calculated only after checkpoint selection.
- E6 pairs: ResNet-18/CIFAR-10 and EfficientNet-B0/CIFAR-100.
- E3 chooses PTQ/QAT and runtime settings using validation data only. Freeze those choices before E4 and E5.
- Weight-range detail: primary E4 PTQ (and the fixed E7a/E7b PTQ settings) use ONNX Runtime `reduce_range=True` with signed INT8 weights. ONNX Runtime describes this as a 7-bit reduced weight range; the installed 1.30.0 quantizer uses `qmin=-64, qmax=64`. QAT uses PyTorch fake-quant weights configured to the full signed range `[-128, 127]`. Both are stored in INT8 tensors, so `reduce_range` narrows representable values but does not pack weights into fewer than one byte each. PTQ/QAT comparisons therefore do not isolate training method from weight range. See the [ONNX Runtime quantization documentation](https://onnxruntime.ai/docs/how-to/quantization.html).
- E9-0 and E9 are complete: all 96 artifacts passed CPU compatibility, the timed-runner smoke passed, and all 960 timed sessions finished without failures. See `results/e9/summary.md` and `results/e9/records/` for per-session data and paired summaries.

## E3 validation-only pilot

The bounded E3 pilot is defined in `results/e3/protocols/pilot_protocol.json`. Since E3 is complete, this command verifies its frozen results without rerunning candidates:

```powershell
python e3_validation_pilot.py --data-root ./data --e2-dir ./results/e2
```

It uses the existing seed-42 checkpoint for each of the eight model/dataset pairs, a fixed stratified 1,000-example validation subset (100 per CIFAR-10 class or 10 per CIFAR-100 class), and calibration subsets sampled only from the fixed 45,000-example training partition. The CIFAR test set is not loaded by the pilot.

To keep the workstation responsive, the controller launches exactly one PTQ or QAT candidate in a fresh child process and waits for it to exit before launching the next. The controller does not import PyTorch or preload the eight datasets/checkpoints. On Windows, each child is created suspended, assigned to a named Job Object, and only then resumed; this enforces a 5 GiB per-process memory cap. Before loading PyTorch or candidate data, the child verifies that it belongs to that exact memory-limited job and rechecks the free-memory reserve, so worker mode cannot be run around the controller safeguards. The controller refuses to start below 10 GiB available memory (5 GiB for the child plus a 5 GiB system reserve) and terminates the child if available memory falls below the reserve while it runs. It enables PyTorch's expandable CUDA allocator segments in candidate workers unless an existing allocator configuration already specifies them. Tune memory limits with `--max-worker-memory-gb` and `--min-free-memory-gb` only after reviewing machine headroom. The child also uses one PyTorch CPU thread, one sequential ONNX Runtime thread, below-normal priority, streamed calibration batches (default size 8), and validation batches of 4 with ONNX Runtime's CPU arena and memory-pattern caching disabled. The E3 one-epoch QAT learning-rate probes use batch size 16 (reduced from 128) to lower activation-memory demand; this batch size is recorded in the results because it is part of the pilot setup. Failed candidates are retained and not retried on resume unless their stage is explicitly selected, for example `--retry-failed-stage qat_learning_rate`. `pilot_state.json` records memory stops and worker peaks, while `pilot_results.csv` includes the configured worker limit and measured peak. On systems without Windows Job Object support, the pilot refuses to launch candidates without a hard memory cap. `worker_process_id` identifies the process that ran each candidate.

The staged screen compares MinMax/Entropy/Percentile at 512 calibration images, then sizes 128/512/2,048 for the selected method, then U8S8/S8S8 and `reduce_range` on/off for the selected calibration configuration. Per-channel weights are held fixed; E7a handles granularity. A separate one-epoch QAT learning-rate screen tests 0.001 and 0.0001 on the E6 model/dataset pairs. The maximum is 72 PTQ conversions plus 4 QAT probes; already-run equivalent PTQ candidates are reused. The common setting at each stage is ranked by number of model/dataset pairs passing both frozen validation gates, then mean accuracy loss, then mean quantized-kernel coverage.

Runnable candidates outside the <=2 pp validation accuracy-loss or >=90% quantized Conv/Gemm-kernel gates remain in the output as degraded. E3 settings were reviewed and frozen on 2026-11-05; passing kernel coverage does not demonstrate a speedup. The frozen PTQ default is MinMax, 128 calibration images (draw seed 2218), per-channel weights, U8S8 and reduce_range=True. The frozen QAT default is learning rate 0.0001, one extra epoch and batch size 16, with reference inference conversion. PTQ passes both gates on 5/8 pairs; corrected QAT passes on 1/2 screened pairs. EfficientNet-B0 remains degraded and must be reported explicitly.

The completed E3 layout is documented in `results/e3/README.md`. Final decisions and the summary stay at the top level; `records/`, `protocols/`, `audits/`, `logs/`, `history/` and `artifacts/` contain the supporting evidence. Live pilots use incrementally updated CSV and state files for recovery; redundant completed-run state files were removed after freezing. `selected_settings.json` is the single authoritative frozen selection.

E3 completion includes a separate inference-export review of the four saved QAT checkpoints. It folds batch normalization through FX reference conversion, preserves learned per-channel weight quantizers as ONNX QDQ, and disables training-time stochastic depth captured by FX. It does not add training or recalibrate weights. Original outcomes are in `results/e3/records/pilot_results.csv`; corrective outcomes are in `records/qat_inference_results.csv`. Corrected exports share the dataset/model artifact directories and use the `qat-reference-lr` prefix. The registered amendment and memory policy are in `protocols/qat_inference_review.json`.

```powershell
python e3_finalize.py
python e3_finalize.py --verify
```

The corrective review uses one worker with a 3 GiB hard process-memory cap and a 4 GiB free-system-memory reserve; it requires 7 GiB free to start. This inference-only policy was registered because the original 10 GiB preflight exceeds the machine's normal available memory with VS Code open. The original training/conversion policy remains recorded separately. The first two ResNet fake-quant comparisons used CPU; the remaining EfficientNet comparisons use CUDA float32 with TF32 disabled after a recorded runtime amendment. Converted-artifact validation and the FP32 reference always use CPU, so the selected accuracy metrics retain the same deployment target.

The finalizer checks planned outcomes, metrics, gate labels, corrected inference graphs and rankings before freezing. The completed outputs are `selected_settings.json`, `summary.md`, `records/failure_log.csv`, `audits/inference_graph_audit.json` and `completion_manifest.json`. Subsequent finalizer and pilot invocations verify the frozen manifest. `audits/cleanup_receipt.json` records removed duplicates, deleted intermediate files, and path updates; unique models and measured results were retained.

E5 used the frozen one-epoch QAT budget and paired every QAT run with a same-checkpoint continued-FP32 control. Across 24 pairs, converted QAT averaged 4.59 percentage points below the control on test accuracy; all QAT artifacts had full optimized quantized-kernel coverage, while 18 missed the validation accuracy gate. These are descriptive results; E10 will perform paired inference. E6 remains a separate 1/3/5/10-epoch sensitivity and cost study and cannot retune the frozen E5 budget. E9 benchmarking batches are specified separately from training and validation batches.

## E4 main PTQ

E4 applies the frozen E3 PTQ configuration to all 24 primary E2 checkpoints (four architectures, two datasets, seeds 42/123/2026). Run or resume with:

```powershell
python e4_main_ptq.py
python e4_main_ptq.py --status
```

Use the pinned `quantenv` environment. `--prepare-only` verifies E3, registers every input/checkpoint hash and the fixed scientific protocol, and does not evaluate test data. Once registered, scientific inputs and runner code cannot change on resume. Completed failures are retained and skipped unless `--retry-failed` is explicitly supplied.

The controller launches one below-normal-priority Windows worker at a time, with one CPU thread, a 4 GiB hard per-process cap and a 3 GiB free-system-memory reserve. It waits for 7 GiB of available RAM before launching and stops if memory falls below the reserve. This accommodates E3's measured EfficientNet MinMax conversion peak near 3.5 GiB while keeping the workstation responsive. Workers verify their exact Job Object membership before loading PyTorch.

Each checkpoint receives a fresh PTQ conversion using MinMax, the same frozen 128-image training-only calibration draw (seed 2218), per-channel weights, U8S8, and reduce_range=True. Seed-42 FP32 ONNX exports reuse the matching hash-verified E3 files; other seeds are exported from their exact E2 checkpoint. Calibration and validation batches remain 8 and 4 respectively.

The full 5,000-example validation partition is evaluated before loading the 10,000-example test set. Support labels use the frozen validation gates against E2's best-validation accuracy and optimized ORT kernel coverage. Failed/degraded outcomes are reported, and test accuracy never changes settings. Both original E2 accuracy anchors and newly measured paired FP32/PTQ CPU accuracy are retained explicitly.

Progress is in `results/e4/state.json`; the fixed protocol is `protocol.json`. Per-run conversion records, logs and restartable evaluation checkpoints are under `runs/<run_id>/`. `records/e4_summary.csv` is updated as runs finish, and `records/failure_log.csv` retains failed-attempt details. Paired validation/test logits, labels and example IDs are saved for E10; completed prediction files are hash-verified and reused on resume. Interrupted evaluation resumes its committed prefix; only an uncommitted tail of at most 64 examples may replay under the identical frozen configuration. Calibration/evaluation times are not E9 latency benchmarks.

E4 started on 2026-11-05. The first live launch exposed a Windows temporary-directory permission issue before any validation/test evaluation. The E4 launcher now confines an inherited-ACL workaround to its own `runtime_tmp/` directory; the scientific protocol is unchanged. Initial failed attempts remain logged, and the background controller uses `--retry-failed` to replace them. Until those retries finish, resume a stopped controller with `python e4_main_ptq.py --retry-failed`.

## E2 FP32 baselines

Run one baseline:

```powershell
python train_baselines.py --dataset cifar10 --model resnet18 --seed 42
```

Resume or run the full 24-run E2 grid:

```powershell
python train_baselines.py --all
```

Each run writes `best_fp32.pt`, `epoch_metrics.csv`, and `run_summary.json` under `results/e2/<dataset>/<model>/seed_<seed>/`. The checkpoint is the epoch with the best validation accuracy. The summary records test accuracy and macro-F1, parameter count, checkpoint size, training time, and test-evaluation time.
The runner skips a complete run only when its saved metadata matches the selected protocol. It refuses to overwrite a non-empty incomplete or incompatible run directory.

## Separate native-resolution stem ablation

The completed primary E2 comparison uses ImageNet-pretrained models and 224x224 inputs. To test whether CIFAR-optimized stems help at native image size without mixing protocols, run the separate scratch profile:

```powershell
python train_baselines.py --profile cifar32_scratch --all
```

This profile uses 32x32 inputs, random initialization, CIFAR-friendly first-stage strides for all four architectures, 40 epochs, batch size 128, SGD with momentum 0.9, learning rate 0.1 with cosine decay, and normalization statistics calculated only on the training partition. Exact settings are recorded in `results/e2_cifar32_scratch/experiment_config.json`. Results go to `results/e2_cifar32_scratch/`, not the completed pretrained E2 output tree. Both profiles use the same fixed data split and seeds (42, 123, 2026); each checkpoint is selected by validation accuracy before test evaluation. The scratch profile is a separate ablation and is not a replacement for primary E2.

## Current progress

- Native-resolution scratch stem ablation: complete for all 24 architecture/dataset/seed combinations. Per-run summaries, checkpoints, and 40-epoch metric logs are saved under `results/e2_cifar32_scratch/`; the combined results are in `results/e2_cifar32_scratch/e2_cifar32_scratch_summary.csv`. The interrupted first attempt is preserved in a `seed_42.interrupted-*` directory and is not included in the summary. These results remain separate from primary E2.
- E0: complete; hardware and package versions recorded.
- E1: complete for all four architectures on CIFAR-10, with 1,000 validation examples. Review `results/e1/summary.md`; a degraded QAT result means conversion runs but does not meet the ONNX Runtime quantized-kernel threshold.
- E2: complete for all 24 architecture/dataset/seed combinations. Every run used the stratified 45,000/5,000/10,000 train/validation/test split. The first CIFAR-10 / ResNet-18 / seed-42 attempt used an incorrect 49,500/500 split and is archived as invalid; its test metric is exploratory only. The 24 valid results are summarized in `results/e2/e2_summary.csv`. Do not treat E1 short fine-tuning metrics as baseline results.
- E3: complete and frozen on 2026-11-05. The original 68 outcomes are preserved, and all four corrective QAT exports reach 100% quantized Conv/Gemm-kernel coverage. The selected QAT setting passes on ResNet-18/CIFAR-10; EfficientNet-B0/CIFAR-100 remains degraded. No E3 test examples were evaluated. See `results/e3/summary.md` and the frozen settings/manifest.
- E4: complete and manifest-verified, 24/24 PTQ runs (14 PASS, 10 DEGRADED, 0 FAIL). All runs reached 100% optimized quantized-kernel coverage; the degraded labels reflect validation accuracy gates. See `results/e4/summary.md` and `records/e4_summary.csv`.
- E5: complete and manifest-verified, 24 QAT runs plus 24 continued-FP32 controls (6 QAT PASS, 18 DEGRADED, 24 controls complete, 0 FAIL). Every QAT artifact reached 100% optimized quantized-kernel coverage; 18 missed the frozen validation accuracy gate. Mean test accuracy was 81.58% for converted QAT and 86.18% for controls; mean paired QAT-control delta was -4.59 pp. Results are descriptive pending E10 inference.
- E6: complete and manifest-verified, 8/8 budget runs (4 PASS, 4 DEGRADED, 0 FAIL). ResNet-18/CIFAR-10 reached 95.57–95.88% test accuracy; EfficientNet-B0/CIFAR-100 reached 73.25–80.64% and remained DEGRADED against the frozen validation gate. All eight artifacts had 100% optimized quantized-kernel coverage. Test metrics were report-only; checkpoints were selected by validation accuracy. See `results/e6/summary.md` and `records/e6_summary.csv`. E6 did not retune E5's one-epoch budget.
- E7a: complete and manifest-verified, 240/240 conditions (101 PASS, 139 DEGRADED, 0 FAIL). All six size/granularity groups reached 100% optimized quantized-kernel coverage. Validation-only ranking favors 128 images/per-channel; test metrics were report-only. See `results/e7a/summary.md` and `records/e7a_summary.csv`.
- E7b: 24/24 conditions have records; current outcomes are 12 PASS, 4 DEGRADED, and 8 FAIL. The remaining Entropy/Percentile failures for MobileNetV2 and EfficientNetB0 still exhausted memory at a 9 GiB worker cap. No controller is active. Do not repeat the same-machine cap retry; use a larger-memory machine or review a memory-efficient streaming calibration implementation before further runs. Fixed settings remain E7a's validation-selected 128 images/per-channel and draw seed 2218.
- E8: complete and manifest-verified, 24/24 FP16 evaluations. All artifacts loaded with CUDAExecutionProvider; paired validation/test predictions are saved and verified against the fixed CIFAR labels and example IDs. The mean paired test accuracy change vs E2 was -0.010 pp; GPU batch-1 timing is separately recorded and is not E9 CPU latency. See `results/e8/summary.md` and `records/e8_summary.csv`.
- E9-0: complete. All 96 artifacts passed the CPU compatibility screen, and the runner smoke passed batch-1 latency and batch-32 throughput paths.
- E9: complete, 960/960 successful sessions across the original 96 artifacts. The original QAT ONNX export stored FP32 weight initializers and therefore was not a size-faithful INT8 artifact. A separate inference-only amendment packed the same QAT weights into INT8 and completed 240/240 CPU sessions; median file size fell from 12.34 MiB to 3.33 MiB with exact parity on the 128-example export check. The rebenchmark did not improve CPU speed: packed QAT remained slower than matched FP32 on this machine/runtime, so do not generalize this as a property of QAT. See `results/e9_qat_packed/report.md` and its records. Original E9 files remain unchanged.
- E10: complete. Analysis covers 384 model/configuration prediction sets, 396 paired comparisons, per-class metrics, QAT cost/recovery and 192 CPU Pareto records. All eight E7b resource failures are listed and excluded from test comparisons; 16 runnable E7b results and all 240 report-only E7a configurations are included. See `results/e10/summary.md` and its manifest. This is a post-hoc synthesis because the individual experiment summaries already reported test results before E10 was consolidated.
