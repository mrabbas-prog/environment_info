# E3 completion review

Frozen at 2026-11-05T13:38:35.624517+05:00.

Selection used validation data only. No test evaluations were performed.

Original outcomes: {'PASS': 15, 'FAIL': 14, 'DEGRADED': 39}.
Corrective inference exports: {'DEGRADED': 3, 'PASS': 1}.

## Frozen settings

PTQ: MinMax, 128 train-only calibration images, per-channel S8 weights, U8 activations, reduce_range=True.
QAT: learning rate 0.0001, 1 extra epoch, batch 16, SGD momentum 0.9, weight decay 0.0001, constant learning rate. Use the reference inference export helper.

Use the same extra epoch, batch size, optimizer, learning rate, schedule and augmentation in the E5 continued-FP32 control.

## Selected validation outcomes

| Condition | Dataset | Architecture | FP32 accuracy | Converted accuracy | Loss (pp) | Integer kernels | Status |
|---|---|---|---:|---:|---:|---:|---|
| PTQ | cifar10 | resnet18 | 97.0% | 96.8% | 0.20 | 100.00% | PASS |
| PTQ | cifar10 | mobilenet_v2 | 96.5% | 96.2% | 0.30 | 100.00% | PASS |
| PTQ | cifar10 | shufflenet_v2_x1_0 | 94.6% | 94.2% | 0.40 | 100.00% | PASS |
| PTQ | cifar10 | efficientnet_b0 | 97.6% | 32.4% | 65.20 | 100.00% | DEGRADED |
| PTQ | cifar100 | resnet18 | 80.6% | 80.0% | 0.60 | 100.00% | PASS |
| PTQ | cifar100 | mobilenet_v2 | 82.0% | 80.2% | 1.80 | 100.00% | PASS |
| PTQ | cifar100 | shufflenet_v2_x1_0 | 64.1% | 60.6% | 3.50 | 100.00% | DEGRADED |
| PTQ | cifar100 | efficientnet_b0 | 85.0% | 17.3% | 67.70 | 100.00% | DEGRADED |
| QAT | cifar10 | resnet18 | 97.0% | 96.6% | 0.40 | 100.00% | PASS |
| QAT | cifar100 | efficientnet_b0 | 85.0% | 73.9% | 11.10 | 100.00% | DEGRADED |

## Interpretation and controls

- E3 completion does not mean every model/dataset pair passed the support gates.
- Entropy and Percentile each failed on seven pairs under the bounded memory policy; MinMax is the operational selection, not a universal accuracy winner.
- EfficientNet-B0 PTQ remains severely degraded on both datasets; preserve and report these outcomes in E4.
- Original QAT export outcomes are preserved; corrected reference inference export determines the final QAT ranking.
- EfficientNet CPU FP32 re-evaluation was 84.9% versus the original E3 reference of 85.0%. Rankings retain the original 85.0% anchor; raw CPU measurements are preserved. The alignment does not change the selected learning rate or gate labels.
- The one-epoch main QAT budget is measured and bounded, not established as optimal. E6 remains a separate 1/3/5/10 epoch sensitivity/cost study.
- The QAT screen covers only two pairs at one seed; E5 must report unsupported or degraded results on other pairs explicitly.
- Kernel coverage counts optimized graph operators; it does not establish an actual latency speedup.
- E9 warm-up, timed iterations, throughput batch and fixed multithread count must be specified separately before benchmarking.

The QAT correction reuses the same trained checkpoint for each learning rate. It folds BN and disables captured training-time stochastic depth for inference. Original exports, metrics and failures remain available in records/pilot_results.csv and history/pre_completion_settings.json.

The two retained ResNet fake-quant comparisons used CPU. After the first unrecorded EfficientNet comparison exceeded ten minutes, that worker was interrupted and the remaining fake-quant comparisons used CUDA float32 with TF32 disabled. This revision was recorded before any EfficientNet corrective outcome. All converted-model metrics and raw FP32 re-evaluations use CPU on the same validation subset; final rankings retain the original E3 FP32 anchors as described above. No GPU latency comparison is made.

E6 follows E5 as an independent budget sensitivity study; it does not choose the already-frozen E5 main budget. E4 and E5 retain all three training seeds. E7 uses seed 42. E9 uses five sessions per artifact/thread setting, all three seeds and two thread settings, for at most 960 sessions.
