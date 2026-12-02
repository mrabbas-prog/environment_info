# Accuracy, Runtime, and Training-Cost Trade-offs in ONNX Quantization of ImageNet-Initialized CIFAR Classifiers

**Manuscript status:** first evidence-based draft. Replace bracketed items after choosing the target venue, author details, citation style, and final scope. Results below are transcribed from the completed experiment records; the statistical synthesis is post hoc.

## Abstract

Quantization is often used to reduce neural-network storage and inference cost, but its effect depends on the model, conversion recipe, execution provider, and hardware. We evaluated post-training quantization (PTQ), quantization-aware training (QAT), and FP16 conversion for ImageNet-initialized ResNet-18, MobileNetV2, ShuffleNetV2, and EfficientNet-B0 classifiers fine-tuned on CIFAR-10 and CIFAR-100. The primary grid comprised 24 model, dataset, and seed combinations. Models used a fixed 45,000/5,000/10,000 train/validation/test split and 224 x 224 ImageNet-normalized inputs. PTQ settings were selected using validation-only pilots and then applied to the primary grid. QAT used a frozen one-epoch recipe and was paired with a continued-FP32 control. CPU performance was measured for FP32, PTQ INT8, QAT INT8, and FP16 artifacts on an Intel Core i5-9500 using ONNX Runtime 1.30.0, two thread settings, and five independent sessions per artifact and setting.

Across architectures, PTQ test-accuracy losses were small for ResNet-18 (-0.07/-0.02 percentage points on CIFAR-10/100), MobileNetV2 (-0.50/-2.36), and ShuffleNetV2 (-1.00/-2.00), but large for EfficientNet-B0 (-60.56/-67.12). QAT was less damaging than PTQ only for EfficientNet-B0; on the other three architectures its mean accuracy change was more negative. This comparison is confounded by weight range: PTQ used ONNX Runtime's reduced signed range [-64,64], while QAT used the full configured INT8 interval [-128,127]. Under the primary one-epoch QAT recipe, accuracy averaged 4.59 points below its continued-FP32 control. E6 showed model-dependent budget sensitivity: EfficientNet-B0/CIFAR-100 improved 7.39 points from the one-epoch condition to the 10-epoch budget after about three hours, yet remained below FP32. This descriptive result covers only two pairs and one seed. FP16 was nearly unchanged from FP32 (-0.01 points). In CPU measurements, PTQ had lower pooled median batch-1 latency than FP32 (paired ratio 0.835 with six intra-op threads) and higher batch-32 throughput, while reducing median artifact size from 12.14 MiB to 3.64 MiB. An inference-only QAT export amendment reduced median QAT file size from 12.34 MiB to 3.33 MiB with exact logit parity on the export check. Packed QAT remained slower than matched FP32 at the median on this CPU/runtime setup; this is specific to the tested export and deployment stack, not a general claim about QAT. FP16 provided smaller files but no pooled CPU speedup. Eight E7b calibration conditions were excluded after resource-limited failures. E10's inferential analysis is post hoc because individual experiment summaries had already reported test results. The findings support model-level, target-stack comparisons rather than relying on pooled means or assuming lower precision guarantees a better deployment trade-off.

**Keywords:** post-training quantization; quantization-aware training; ONNX Runtime; CIFAR-10; CIFAR-100; CPU inference; model compression

## 1. Introduction

Convolutional neural networks can be expensive to store and execute, particularly when a model must run on a constrained device. Quantization reduces the numerical precision used to represent model weights and activations. Integer-only inference schemes can reduce storage and may accelerate inference on hardware with suitable integer kernels, but the outcome depends on both the quantization method and the target implementation [Jacob et al., 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Jacob_Quantization_and_Training_CVPR_2018_paper.html). Quantization-aware training (QAT) exposes training to quantization effects; post-training quantization (PTQ) converts an already-trained model using calibration data. Neither method alone guarantees lower latency or preserved accuracy on a particular runtime.

That qualification matters because model architecture and hardware interact. ShuffleNet V2 explicitly emphasizes measured speed and memory access behavior over indirect complexity measures alone [Ma et al., 2018](https://openaccess.thecvf.com/content_ECCV_2018/html/Ningning_Light-weight_CNN_Architecture_ECCV_2018_paper.html). MobileNetV2 was designed around inverted residual blocks and linear bottlenecks for resource-constrained inference [Sandler et al., 2018](https://openaccess.thecvf.com/content_cvpr_2018/papers/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper). These architectural differences motivate testing several model families on the same machine rather than treating an INT8 file as evidence of a speedup. ONNX Runtime also supports distinct quantization representations and execution-provider behavior, making runtime and provider part of the experimental condition ([ONNX Runtime quantization documentation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)).

This study evaluates accuracy, CPU inference efficiency, and training cost across four ImageNet-initialized architectures and two CIFAR datasets. The aim is not to establish that one method is universally best. Instead, it is to document how fixed PTQ and QAT recipes behave across model/dataset pairs, whether CPU improvements accompany quantization, and what accuracy and training costs accompany those improvements.

The study addresses these questions:

1. How does the frozen PTQ configuration affect test accuracy relative to paired FP32 outputs?
2. How does converted QAT compare with both continued-FP32 controls and the original FP32 checkpoints?
3. How do PTQ calibration size and weight granularity affect results in the registered E7a sweep?
4. What can be concluded from the E7b calibration-method comparison after accounting for resource-limited conditions?
5. How do FP32, PTQ INT8, QAT INT8, and FP16 compare in CPU latency, throughput, artifact size, and process memory on one fixed workstation?
6. How do QAT test accuracy and training cost change across the measured budgets, and how do those changes vary across the two tested model/dataset pairs?

The main contributions are a matched, multi-architecture evaluation with preserved per-example predictions; a repeated CPU benchmark of all compatible primary artifacts; and an explicit accounting of degraded outcomes and resource exclusions. The combined statistical analysis is exploratory and post hoc, as detailed below.

## 2. Materials and Methods

### 2.1 Datasets, splits, and preprocessing

Experiments used CIFAR-10 and CIFAR-100, with official test sets of 10,000 images. The original 50,000-image training partitions were divided into 45,000 training examples and 5,000 validation examples using a stratified split with seed 42. The fixed test partitions were used for final reported metrics. CIFAR images were resized from 32 x 32 to 224 x 224 using bilinear interpolation with `align_corners=False`, converted to float32, and normalized using ImageNet channel means and standard deviations. A separate CIFAR-32 scratch ablation was completed but is outside the primary pretrained 224 x 224 comparison.

### 2.2 Architectures and FP32 baselines

The four architectures were ResNet-18 [He et al., 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html), MobileNetV2, ShuffleNetV2, and EfficientNet-B0 [Tan and Le, 2019](https://proceedings.mlr.press/v97/tan19a.html). Each used ImageNet-pretrained torchvision weights and was fine-tuned for up to 10 epochs on each dataset. The primary grid crossed four architectures, two datasets, and training seeds 42, 123, and 2026, for 24 checkpoints. SGD with momentum 0.9, batch size 128, initial learning rate 0.01, weight decay 0.0001, and cosine learning-rate decay were used for the FP32 baselines. Checkpoints were selected by validation accuracy.

### 2.3 Validation-only selection and quantized methods

Before the main quantization runs, E3 used bounded validation-only pilots to select PTQ and QAT settings. The frozen PTQ recipe used MinMax calibration, 128 training-partition images selected with draw seed 2218, per-channel signed INT8 weights, unsigned 8-bit activations, and `reduce_range=True`. ONNX Runtime describes reduced range as 7-bit weight quantization ([ONNX Runtime quantization documentation](https://onnxruntime.ai/docs/how-to/quantization.html)); in the recorded ONNX Runtime 1.30.0 environment, the signed reduced qrange was `[-64, 64]`. The ONNX initializers remain INT8; reduced range narrows their representable values rather than packing them into sub-byte storage. The fixed calibration draw was shared across the E4 checkpoint seeds for a given dataset. A model was labelled fully supported when validation accuracy loss was no more than 2 percentage points and optimized ONNX Runtime quantized Conv/Gemm-kernel coverage was at least 90%; runnable configurations outside either gate were retained as degraded.

E4 applied the frozen PTQ recipe to all 24 primary checkpoints. Its report contains 14 PASS and 10 DEGRADED outcomes, with no failed conversions. The labels are validation-gate outcomes; test metrics did not select settings.

E5 applied QAT initialized from the matching E2 checkpoint, using one extra epoch, learning rate 0.0001, batch size 16, SGD momentum 0.9, weight decay 0.0001, and a constant schedule. PyTorch fake quantization configured per-channel signed weights with `quant_min=-128` and `quant_max=127`, and unsigned activations with `[0,255]` bounds. QAT was converted to an inference ONNX graph before evaluation. Each QAT run was paired with one extra epoch of continued FP32 training from the same E2 checkpoint. The control used the paired data split and deterministic augmentation/order. Converted QAT, not the fake-quant training graph, is the deployment result. E5 completed 24 QAT and 24 control runs; QAT outcomes were 6 PASS and 18 DEGRADED.

The primary PTQ and QAT recipes therefore use different signed weight ranges: PTQ `[-64,64]` under ONNX Runtime `reduce_range=True`, versus QAT configured for the full INT8 interval `[-128,127]`. Both use one-byte INT8 storage after the packed-QAT export amendment. Because no full-range PTQ or reduced-range QAT control was run across the primary grid, PTQ-versus-QAT differences combine training/conversion method with weight-range effects and cannot be attributed to method alone.

E6 evaluated 1-, 3-, 5-, and 10-epoch QAT budgets for ResNet-18/CIFAR-10 and EfficientNet-B0/CIFAR-100, using seed 42 and the same initial checkpoint within each pair. The highest converted-model validation accuracy selected the checkpoint within each budget. Test outcomes did not select budgets. This is a descriptive budget sensitivity study over two pairs and one seed, not a search for a generally optimal QAT duration.

### 2.4 Calibration sweeps

E7a crossed calibration sizes 128, 512, and 2,048 with per-tensor and per-channel weights, five training-only stratified draws per size, and eight seed-42 model/dataset pairs, producing 240 fixed conditions. E7b compared MinMax, Entropy, and Percentile at 128 calibration images, per-channel weights, and draw seed 2218 across the same eight pairs. E7a and E7b are treated as report-only exploratory sweeps because test metrics were calculated for the fixed conditions and are included here descriptively. E7b produced 16 runnable results (12 PASS, 4 DEGRADED); eight Entropy/Percentile conditions for MobileNetV2 and EfficientNet-B0 failed from memory allocation errors. Those eight conditions are resource exclusions, not accuracy failures.

### 2.5 FP16 evaluation

E8 converted each of the 24 E2 checkpoints to FP16 ONNX while retaining float32 model inputs and outputs. Validation and official test predictions were saved with labels and example IDs. E8 used ONNX Runtime 1.30.0 with CUDAExecutionProvider for evaluation and separately reported GPU batch-1 timing. These GPU times are not included in CPU comparisons.

### 2.6 CPU benchmark

E9 measured 96 artifacts: FP32, E4 PTQ INT8, E5 QAT INT8, and E8 FP16 for each of the 24 model/dataset/seed checkpoints. Each artifact was run with one and six intra-op threads, one inter-op thread, sequential execution, and graph optimization enabled in ONNX Runtime 1.30.0 using CPUExecutionProvider. Five independent sequential processes were used for each artifact/thread pair, for 960 sessions total. Each process used 25 batch-1 warmups and 100 timed batch-1 calls; the median and 95th percentile were retained. Throughput used batch size 32 with three warmup batches and ten timed batches. Preprocessing and session creation were excluded from inference timing; session creation was measured separately. Process peak working set, peak pagefile use, and private usage were captured on Windows. Five rounds passed the protocol’s mean system-CPU idle gate of 10% or less. No energy measurement was made. The original E5 QAT export retained FP32 weight initializers before QDQ nodes. We therefore created an inference-only amendment that stored the same learned quantized weights as INT8 initializers while retaining QAT scales, zero-points, and graph operations. No retraining or recalibration was performed. All 24 amended artifacts had exact logit parity on a fixed 128-example export-integrity check, and were benchmarked for five repeats at both thread settings (240 sessions) under the same E9 runner settings. These sessions were collected later than original E9 and were not interleaved; their speed comparisons are descriptive. See `results/e9_qat_packed/report.md` for the amendment protocol and records.

The workstation used an Intel Core i5-9500 (six physical and logical cores, AVX2), 16 GiB RAM, and an NVIDIA GeForce RTX 3060 for training. The primary CPU benchmark used ONNX Runtime 1.30.0 CPUExecutionProvider. The recorded software environment included Python 3.11.17, PyTorch 2.5.1, torchvision 0.20.1, ONNX 1.22.0, and NumPy 2.0.1.

### 2.7 Outcomes and statistical analysis

Accuracy and macro-F1 were recomputed from saved test logits. Paired predictions were aligned by original example ID and labels were required to match. Accuracy differences are reported in percentage points. For paired contrasts, 95% pointwise intervals used 10,000 paired bootstrap replicates with a fixed seed. Two-sided exact McNemar tests used discordant paired correctness outcomes; Holm step-down adjustment was applied across 396 comparisons. Per-class precision, recall, F1, and support were also calculated.

The bootstrap intervals condition on each fixed trained model and test set; they do not estimate variation across training seeds. The multiple comparisons are mostly checkpoint-level comparisons, and not all represent independent hypotheses. E7a/E7b are exploratory sweeps. Further, individual experiments had already exposed and summarized their test outcomes before E10 locked its combined analysis protocol. The E10 statistical results must therefore be interpreted as a post-hoc synthesis, not a preregistered confirmatory analysis.

### 2.8 Data and reproducibility

Protocols, run-level records, per-example prediction files, checksums, and completion manifests are stored under `results/`. E10's input lock and analysis outputs are under `results/e10/`; E9 raw sessions and samples are under `results/e9/records/`. The eight E7b resource exclusions and their recorded errors are listed in `results/e10/records/e7b_exclusions.csv`.

## 3. Results

### 3.1 FP32 reference performance

The 24 E2 checkpoints averaged 86.68% test accuracy and 0.8657 macro-F1 across the two datasets, models, and seeds. Mean accuracy was 95.70% on CIFAR-10 and 77.66% on CIFAR-100. These pooled figures describe a heterogeneous model grid and are not a single-model performance estimate.

### 3.2 PTQ and QAT accuracy by architecture

The pooled E4 PTQ change was -16.70 percentage points, but it is dominated by EfficientNet-B0. The table reports mean test-accuracy changes from the E2 FP32 reference, averaged over three seeds for each model/dataset cell. The PTQ and QAT cells use the frozen recipes described in Methods.

| Architecture | PTQ CIFAR-10 (pp) | PTQ CIFAR-100 (pp) | QAT CIFAR-10 (pp) | QAT CIFAR-100 (pp) |
|---|---:|---:|---:|---:|
| ResNet-18 | -0.07 | -0.02 | -0.44 | -1.64 |
| MobileNetV2 | -0.50 | -2.36 | -2.46 | -6.93 |
| ShuffleNetV2 | -1.00 | -2.00 | -7.34 | -7.33 |
| EfficientNet-B0 | -60.56 | -67.12 | -4.49 | -10.15 |

EfficientNet-B0 accounts for about 96% of the summed PTQ loss across the eight model/dataset cells (using the rounded table means). For the other three architectures, QAT's mean change was more negative than PTQ's on both datasets. QAT was less negative than PTQ only for EfficientNet-B0. These are observed results for the frozen recipes, not a causal ranking of PTQ and QAT: PTQ used a reduced signed weight range and QAT used the full configured INT8 range, so method and range effects were not separated.

Across the 24 matched E4 comparisons, PTQ averaged 16.70 percentage points lower accuracy than its paired FP32 outputs; mean changes were -15.53 points on CIFAR-10 and -17.87 points on CIFAR-100, with per-checkpoint changes from -73.65 to +0.10 points. Seventeen of 24 McNemar tests were significant after global Holm correction. E4 had 14 PASS and 10 DEGRADED validation-gate outcomes; these labels do not imply test-set accuracy preservation. The PTQ–FP32 effect includes conversion and the selected reduced weight range; the study did not isolate those contributions.

The E4 export records show 100% optimized quantized Conv/Gemm-kernel coverage across all 24 runs. Thus operator execution coverage alone did not ensure that PTQ preserved predictive accuracy. The effect is highly architecture-dependent, so the model-level table and per-run records are more informative than the pooled E4 mean.

### 3.3 QAT and continued-FP32 control

Across 24 matched E5 pairs, converted QAT averaged 4.59 percentage points below continued-FP32 control. The paired difference ranged from -12.60 to -0.19 points; 21 of 24 McNemar tests were significant after Holm correction. Compared with the original E2 FP32 outputs, QAT averaged -5.10 points and the continued-FP32 controls averaged -0.50 points. QAT used about 12.39 minutes of training on average versus 1.88 minutes for the continued-FP32 control. In the model-level comparison above, QAT was less negative than PTQ only for EfficientNet-B0. Because the PTQ and QAT weight ranges differ, this observed pattern cannot be attributed to training approach alone.

In E6, budgets longer than one epoch used an average 57.5 additional training minutes and changed test accuracy by a mean +3.47 points relative to the paired one-epoch E6 condition. The effect ranged from -0.08 to +8.64 points across the eight registered budget comparisons. Three of the eight paired tests were significant after Holm adjustment. The change depended on the pair: ResNet-18/CIFAR-10 moved only from 95.57% at one epoch to 95.88% at the three-epoch budget, while EfficientNet-B0/CIFAR-100 rose from 73.25% at one epoch to 80.64% under the 10-epoch budget (+7.39 points; selected checkpoint epoch 8). The latter run used 10,749.7 seconds of training (about 3.0 hours) and remained 4.78 points below its E2 FP32 test reference of 85.42%; it also remained DEGRADED against the frozen validation gate at every budget. Thus, within the tested scope, a longer budget substantially improved this EfficientNet-B0 result at substantial training cost, without closing its FP32 gap. These observations are conditional on the two tested pairs and seed 42 and do not establish a general QAT budget effect.

### 3.4 FP16 result

Across 24 E8 comparisons, FP16 differed from paired FP32 by -0.01 percentage points on average, with a range from -0.09 to +0.05 points. None of the paired comparisons was significant after Holm correction. E8 completed all 24 evaluations. Mean FP16 test accuracy was 86.67%, and the average artifact size was about half of FP32. E8 GPU batch-1 latency is reported separately and is not compared to E9 CPU latency.

### 3.5 Calibration sweeps and exclusions

E7a completed all 240 registered size/granularity/draw conditions. The average test accuracy difference from paired FP32 across these report-only configurations was -26.05 points, with substantial variation among the configurations. This average should not be interpreted as the expected effect of a selected deployment configuration: the sweep includes deliberately varied calibration settings and the combined analysis is post hoc. The validation-only pilot ranked 128 images with per-channel weights most favorably among the tested sizes/granularities, but this did not make the exploratory test sweep confirmatory.

E7b produced 16 runnable conditions and eight memory failures. Among the runnable conditions, the mean paired accuracy difference versus FP32 was -8.94 points. On the four model/dataset pairs for which all three methods completed, paired calibration-method differences were close to zero on average and none of 12 pairwise McNemar tests survived the global Holm correction. The four triples cover ResNet-18 and ShuffleNetV2 on both datasets; they do not support a conclusion for MobileNetV2 or EfficientNet-B0 under Entropy or Percentile. The eight failed calibration runs are listed as resource-limited exclusions.

### 3.6 CPU inference efficiency

All 960 E9 sessions completed with no failed attempts and yielded 96,000 batch-1 latency samples. Pooled summaries across 120 sessions per artifact type/thread condition are shown below. Since this pool combines different architectures, paired ratios provide the more relevant method comparison.

| Artifact | Threads | Batch-1 median latency (ms) | Median of session p95 (ms) | Batch-32 throughput (images/s) | Artifact size (MiB) | Peak working set (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 1 | 10.213 | 10.921 | 93.8 | 12.14 | 386.0 |
| FP32 | 6 | 3.538 | 4.615 | 206.9 | 12.14 | 386.7 |
| PTQ INT8 | 1 | 8.692 | 9.314 | 130.8 | 3.64 | 176.8 |
| PTQ INT8 | 6 | 3.204 | 3.578 | 408.4 | 3.64 | 177.9 |
| QAT INT8, packed export | 1 | 14.531 | 17.365 | 65.1 | 3.33 | 296.1 |
| QAT INT8, packed export | 6 | 4.129 | 7.995 | 175.7 | 3.33 | 297.0 |
| FP16 | 1 | 12.009 | 12.625 | 62.9 | 6.11 | 649.9 |
| FP16 | 6 | 4.326 | 4.949 | 112.5 | 6.11 | 626.4 |

In matched artifact/thread/repeat comparisons, the median PTQ-to-FP32 batch-1 latency ratio was 0.843 at one thread and 0.835 at six threads. The corresponding median throughput ratios were 1.394 and 1.878. PTQ artifact size fell from a median 12.14 MiB for FP32 to 3.64 MiB. For packed QAT, the median latency ratios against FP32 were 1.288 at one thread and 1.798 at six threads; the corresponding throughput ratios were 0.799 and 0.633. The packed-vs-FP32 ratios match each dataset, architecture, seed, thread setting, and repetition, but the new QAT and original FP32 sessions were collected on different dates. Packing reduced median QAT file size from 12.34 MiB to 3.33 MiB, below the PTQ median of 3.64 MiB, but did not improve the QAT CPU timings. FP16 latency ratios were 1.002 and 1.003. These results describe this model grid and runtime/hardware setup, not QAT generally. The initial uncompressed QAT timing is retained in the original E9 records; the amendment report supersedes it for QAT file size and the updated CPU comparison.

### 3.7 Joint accuracy and efficiency

The original E10 Pareto table combines test accuracy with the original E9 QAT export size and timings. It should not be used for final QAT storage or CPU-efficiency comparisons; the packed-QAT amendment supplies those updated measurements while leaving the accuracy analyses unchanged. No one representation dominated every other representation on every metric. PTQ offered a pooled size/speed advantage but incurred a large and model-dependent accuracy cost. Packed QAT reduced file size substantially but was slower than matched FP32 at the median in this measured CPU setup. FP16 reduced artifact size with nearly unchanged accuracy but did not produce a CPU speedup. The per-checkpoint frontier records should be used for deployment decisions; the aggregate table alone conceals meaningful architecture differences.

## 4. Discussion

The primary practical finding is that quantization quality is a property of the complete deployment path, not merely of bit width or quantized-kernel coverage. PTQ achieved CPU efficiency gains and reduced file size and process working set. Its pooled test-accuracy loss, however, primarily reflects a severe EfficientNet-B0 drop; mean changes for ResNet-18, MobileNetV2, and ShuffleNetV2 were much smaller. Full optimized quantized-kernel coverage did not ensure a small accuracy drop. A deployment decision based only on conversion success, operator coverage, or the pooled mean would therefore be inadequate for this model grid.

The QAT conclusion is conditional on the training budget. Under E5's frozen one-epoch recipe, converted QAT underperformed a paired continued-FP32 control by 4.59 points on average. E6 shows why that result should not be generalized across budgets: EfficientNet-B0/CIFAR-100 improved by 7.39 points from its one-epoch to 10-epoch budget, at about three hours of training, but remained 4.78 points below the FP32 reference and below the frozen validation gate. ResNet-18/CIFAR-10 changed much less. Since E6 sampled only two pairs at one seed, it establishes that budget effects can differ by model/dataset in these runs; it does not estimate a universal longer-training benefit. The original inference export did not store weights in INT8; the packed amendment corrected storage without changing checked logits, but did not improve CPU speed on this machine. That timing observation is specific to the tested QAT export, ONNX Runtime CPU execution, and processor; it is not evidence that QAT is intrinsically slower.

FP16 preserved the FP32 accuracy profile and halved artifact size on average, but the CPU measurements did not show a speed advantage. This is consistent with the broader point that lower precision helps only when the target hardware and runtime execute the relevant operators efficiently. Our E8 FP16 measurements used CUDA and are intentionally kept separate from the E9 CPU data.

The E7 calibration sweeps are valuable as records of sensitivity and failure behavior, but they should not be promoted as confirmatory evidence. E7a includes a broad test-evaluated sweep, while E7b has incomplete method coverage due to memory limits. In particular, the calibration-method comparison applies only to the four complete ResNet-18/ShuffleNetV2 triples. The remaining eight E7b conditions must remain exclusions, not be imputed or described as low-accuracy runs.

Finally, E10's test-set contrasts were calculated after per-experiment test results had already been summarized. Holm correction addresses the specified family of p-values; it cannot reverse prior test-set exposure or turn the analysis into a preregistered confirmatory study. The manuscript should present confidence intervals and adjusted tests as post-hoc evidence, with the primary emphasis on the paired effect estimates and heterogeneous model-level outcomes.

## 5. Limitations

1. **Post-hoc combined inference.** Test metrics were reported in individual experiment outputs before the E10 combined analysis was locked. E7a/E7b are explicitly exploratory. Statistical significance should not be framed as prospective confirmation.
2. **Training-seed coverage.** E4, E5, and E8 used three training seeds, but E7a/E7b and E6 used seed 42 only. E6 also covered just two model/dataset pairs.
3. **Resource-limited method coverage.** Eight E7b Entropy/Percentile conditions failed during calibration from memory allocation. The three-method comparison excludes those pairs and cannot establish algorithm behavior for MobileNetV2/EfficientNet-B0 under those methods.
4. **Hardware/runtime specificity.** CPU timings were collected on one six-core Intel i5-9500 system with ONNX Runtime 1.30.0. Results may differ on other processors, runtime versions, threading configurations, and providers.
5. **Input distribution and resolution.** Models were ImageNet-initialized and evaluated on CIFAR images enlarged to 224 x 224. Results do not directly establish performance for native-resolution CIFAR training or larger natural-image datasets.
6. **QAT recipe and budget scope.** The primary QAT comparison used one frozen learning rate, one extra epoch, and batch size 16. E6 tested 1-, 3-, 5-, and 10-epoch budgets for only two pairs at seed 42. Its model-dependent changes, including the roughly three-hour EfficientNet-B0/CIFAR-100 run that remained below FP32, do not establish a general accuracy-versus-compute curve or an optimal budget.
7. **Weight-range mismatch.** Primary PTQ uses ONNX Runtime's reduced signed range `[-64,64]`, while QAT uses the full configured INT8 interval `[-128,127]`. This was not factorially controlled, so PTQ/QAT accuracy and runtime contrasts cannot be interpreted as pure method effects. Both use INT8 storage; reduced range does not imply sub-byte packing.
8. **QAT CPU timing amendment.** The 240 packed-QAT sessions were collected after the original E9 sessions and were not interleaved with fresh FP32 sessions. Although the idle gate and machine settings were matched, background state could differ across dates; packed-QAT/FP32 timing ratios are descriptive. The 128-example parity check found exact logits but is not an exhaustive formal proof for all inputs.
9. **Energy not measured.** The study measured latency, throughput, file size, and process memory, but did not use calibrated power instrumentation. No energy conclusions are drawn.
10. **Statistical unit.** Per-example bootstrap intervals condition on each fixed model. The five E9 sessions quantify runtime repeatability, not independent model-training replication. Checkpoint-level tests also share datasets and design choices and should not be interpreted as 396 independent scientific replications.

## 6. Conclusion

Across four architectures and two CIFAR datasets, PTQ's pooled accuracy loss was concentrated in EfficientNet-B0; mean changes for the other three models were comparatively small. QAT comparisons are budget-conditional: the primary one-epoch recipe underperformed its continued-FP32 control on average, while E6's 10-epoch EfficientNet-B0/CIFAR-100 condition gained 7.39 points over its one-epoch condition after about three hours and still remained below FP32. E6 covered only two pairs at one seed, so neither result establishes a universal QAT effect or optimal budget. PTQ/QAT accuracy comparisons are also confounded by different weight ranges. The packed QAT inference artifact was smaller than FP32 and PTQ, but slower than matched FP32 at the median in this particular setup; that timing result should not be generalized to QAT across implementations or hardware. FP16 retained accuracy and reduced file size, but did not accelerate CPU inference. These conclusions are specific to the frozen recipes and workstation used here, and the combined statistical analysis is post hoc.

## References

1. Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., and Kalenichenko, D. “Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.” *Proceedings of CVPR*, 2018. [Paper](https://openaccess.thecvf.com/content_cvpr_2018/html/Jacob_Quantization_and_Training_CVPR_2018_paper.html).
2. He, K., Zhang, X., Ren, S., and Sun, J. “Deep Residual Learning for Image Recognition.” *Proceedings of CVPR*, 2016. [Paper](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html).
3. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., and Chen, L.-C. “MobileNetV2: Inverted Residuals and Linear Bottlenecks.” *Proceedings of CVPR*, 2018. [Paper](https://openaccess.thecvf.com/content_cvpr_2018/papers/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper).
4. Ma, N., Zhang, X., Zheng, H.-T., and Sun, J. “ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design.” *Proceedings of ECCV*, 2018. [Paper](https://openaccess.thecvf.com/content_ECCV_2018/html/Ningning_Light-weight_CNN_Architecture_Design_ECCV_2018_paper.html).
5. Tan, M. and Le, Q. V. “EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.” *Proceedings of ICML*, 2019. [Paper](https://proceedings.mlr.press/v97/tan19a.html).
6. ONNX Runtime. “Quantize ONNX models.” [Documentation](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
7. Krizhevsky, A. “Learning Multiple Layers of Features from Tiny Images.” Technical report, University of Toronto, 2009. [Report](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf).

## Author completion checklist

- Add author names, affiliations, corresponding author, funding, and acknowledgements.
- Choose a target venue and format the manuscript and references to its requirements.
- Review all per-model E4 and E5 effects, not only the pooled means; explain severe drops with the artifact-level records and deployment context.
- Confirm exact training schedule, augmentation, checkpoint, model-weight, and data provenance details from the locked protocols before finalizing Methods.
- Reconcile any target venue's rules for post-hoc testing and test-set reuse; retain the post-hoc disclosure.
- Generate publication figures from `results/e10/records/` and include uncertainty and the E7b exclusions.
- Have a domain reviewer audit the claims against the frozen records and source manifests.
