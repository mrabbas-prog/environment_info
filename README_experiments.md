# Quantization experiments

The experiment tracker is `experiments/quantization_experiment_plan.xlsx`. The E2-completed snapshot, with all run rows reconciled, is `experiments/quantization_experiment_plan_e2_complete.xlsx`. The E0 hardware/software record is in `results/e0/env_report.json`.

Python implementations live in `src/quantbench/`; root-level Python files are compatibility launchers.

## Locked protocol

- ImageNet-pretrained torchvision models; resize CIFAR images to 224x224 and normalize with ImageNet statistics.
- CIFAR-10 and CIFAR-100, each split into 45,000 training, 5,000 validation, and 10,000 test examples. The train/validation split is stratified with fixed split seed 42.
- Training seeds: 42, 123, and 2026.
- FP32 baseline: SGD, momentum 0.9, batch size 128, 10 epochs. The runner currently uses learning rate 0.01, weight decay 0.0001, and cosine learning-rate decay.
- Select checkpoints by validation accuracy. Test metrics are calculated only after checkpoint selection.
- E6 pairs: ResNet-18/CIFAR-10 and EfficientNet-B0/CIFAR-100.
- E3 chooses PTQ/QAT and runtime settings using validation data only. Freeze those choices before E4 and E5.
- The E9 repeated-session count is provisional in the tracker and will be extended/confirmed later.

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
