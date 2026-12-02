# E4 main PTQ

Completed outcomes: 24/24. Counts: {'PASS': 14, 'DEGRADED': 10, 'FAIL': 0}.

Fixed E3 settings: MinMax, 128 train-only images, calibration seed 2218, per-channel S8 weights, U8 activations, reduce_range=True.

Support labels use validation accuracy loss <=2 pp against the exact E2 checkpoint and >=90% optimized quantized Conv/Gemm kernels. Test outcomes never select settings.

Detailed results: records/e4_summary.csv. Paired validation/test logits, labels and example IDs are saved under runs/<run_id>/ for E10. Evaluation time is not an E9 latency measurement.
