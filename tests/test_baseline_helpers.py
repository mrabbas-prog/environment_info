import os
import sys
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantbench.baseline_data import stratified_split
from quantbench.evaluation import macro_f1_from_logits
from quantbench.models import MODEL_NAMES, build_model, make_qat_model
from quantbench.baseline_training import is_completed_run
from quantbench.train_baselines import build_parser, configure_profile
from quantbench.onnx_utils import ArrayReader
from quantbench.e3_pilot import (
    PilotRunner,
    GIB,
    QAT_BATCH_SIZE,
    _check_memory_headroom,
    _gate_result,
    _calibration_indices,
    _worker_environment,
    _move_qat_model_to_device,
    _prep_batches,
    _stratified_validation_indices,
    build_parser as build_e3_parser,
    select_common_candidate,
)


class StratifiedSplitTests(unittest.TestCase):
    def test_cifar10_split_has_45k_training_and_5k_validation_examples(self):
        labels = np.repeat(np.arange(10), 5000)

        train_indices, val_indices = stratified_split(
            labels, num_classes=10, val_per_class=500, seed=42
        )

        self.assertEqual(len(train_indices), 45000)
        self.assertEqual(len(val_indices), 5000)
        np.testing.assert_array_equal(
            np.bincount(labels[val_indices], minlength=10),
            np.full(10, 500),
        )

    def test_cifar100_split_is_stratified(self):
        labels = np.repeat(np.arange(100), 500)

        train_indices, val_indices = stratified_split(
            labels, num_classes=100, val_per_class=50, seed=42
        )

        self.assertEqual(len(train_indices), 45000)
        self.assertEqual(len(val_indices), 5000)
        np.testing.assert_array_equal(
            np.bincount(labels[val_indices], minlength=100),
            np.full(100, 50),
        )

    def test_e3_calibration_samples_are_fixed_size_and_training_only(self):
        labels = np.repeat(np.arange(10), 5000)
        train_indices, val_indices = stratified_split(
            labels, num_classes=10, val_per_class=500, seed=42
        )

        calibration = _calibration_indices(
            labels, train_indices, num_classes=10, count=128, seed=714
        )

        self.assertEqual(len(calibration), 128)
        self.assertEqual(len(np.unique(calibration)), 128)
        self.assertEqual(len(np.intersect1d(calibration, val_indices)), 0)
        np.testing.assert_array_equal(
            _calibration_indices(
                labels, train_indices, num_classes=10, count=128, seed=714
            ),
            calibration,
        )

    def test_e3_validation_subset_is_stratified_and_reproducible(self):
        labels = np.repeat(np.arange(100), 500)
        _, val_indices = stratified_split(
            labels, num_classes=100, val_per_class=50, seed=42
        )

        selected = _stratified_validation_indices(
            labels, val_indices, num_classes=100, count=1000, seed=143
        )

        self.assertEqual(len(selected), 1000)
        np.testing.assert_array_equal(
            np.bincount(labels[selected], minlength=100),
            np.full(100, 10),
        )
        np.testing.assert_array_equal(
            _stratified_validation_indices(
                labels, val_indices, num_classes=100, count=1000, seed=143
            ),
            selected,
        )

    def test_calibration_reader_streams_and_rewinds_batches(self):
        batches = (batch for batch in (np.array([1]), np.array([2])))
        reader = ArrayReader("input", batches)

        self.assertEqual(reader.get_next(), {"input": np.array([1])})
        self.assertEqual(reader.get_next(), {"input": np.array([2])})
        self.assertIsNone(reader.get_next())

    def test_calibration_reader_rewinds_batch_factory(self):
        reader = ArrayReader(
            "input", lambda: iter((np.array([1]), np.array([2])))
        )

        self.assertEqual(reader.get_next(), {"input": np.array([1])})
        reader.rewind()
        self.assertEqual(reader.get_next(), {"input": np.array([1])})

    def test_e3_runner_reuses_cached_dataset(self):
        from quantbench.e3_pilot import PilotRunner

        runner = PilotRunner.__new__(PilotRunner)
        cached = {"base": object()}
        runner.dataset_cache = {"cifar10": cached}

        self.assertIs(runner._dataset("cifar10"), cached)


class E3CandidateSelectionTests(unittest.TestCase):
    def test_qat_fake_quant_buffers_follow_training_device(self):
        import torch
        import torch.nn as nn

        class TinyClassifier(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(3, 4, kernel_size=1)
                self.relu = nn.ReLU()
                self.pool = nn.AdaptiveAvgPool2d((1, 1))
                self.fc = nn.Linear(4, 2)

            def forward(self, inputs):
                outputs = self.pool(self.relu(self.conv(inputs)))
                return self.fc(outputs.flatten(1))

        device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        )
        qat_model = make_qat_model(TinyClassifier(), resolution=8)
        qat_model = _move_qat_model_to_device(qat_model, device).train()
        inputs = torch.randn(2, 3, 8, 8, device=device)

        logits = qat_model(inputs)

        self.assertEqual(logits.device, device)
        for module in qat_model.modules():
            if hasattr(module, "activation_post_process"):
                fake_quant = module.activation_post_process
                scale = getattr(fake_quant, "scale", None)
                if isinstance(scale, torch.Tensor):
                    self.assertEqual(scale.device, device)

    def test_e3_qat_uses_reduced_candidate_batch_size(self):
        self.assertEqual(QAT_BATCH_SIZE, 16)

    def test_candidate_selection_ignores_empty_metrics_from_failed_rows(self):
        rows = [
            {
                "calibration_method": "MinMax",
                "status": "PASS",
                "accuracy_loss_pp": 1.0,
                "ort_quantized_kernel_coverage": 0.95,
            },
            {
                "calibration_method": "MinMax",
                "status": "FAIL",
                "accuracy_loss_pp": "",
                "ort_quantized_kernel_coverage": "",
            },
            {
                "calibration_method": "Entropy",
                "status": "FAIL",
                "accuracy_loss_pp": "",
                "ort_quantized_kernel_coverage": "",
            },
        ]

        selected, rankings = select_common_candidate(
            rows, "calibration_method", ("MinMax", "Entropy"),
            accuracy_threshold=2.0, kernel_threshold=0.9,
        )

        self.assertEqual(selected, "MinMax")
        self.assertEqual(rankings[0]["pairs_with_metrics"], 1)
        self.assertEqual(rankings[0]["pairs_failed"], 1)

    def test_candidate_selection_rejects_all_unmeasurable_candidates(self):
        rows = [
            {
                "calibration_method": "MinMax",
                "status": "FAIL",
                "accuracy_loss_pp": None,
                "ort_quantized_kernel_coverage": None,
            },
            {
                "calibration_method": "Entropy",
                "status": "FAIL",
                "accuracy_loss_pp": "",
                "ort_quantized_kernel_coverage": "",
            },
        ]

        with self.assertRaisesRegex(
            RuntimeError, "produced measurable results"
        ):
            select_common_candidate(
                rows, "calibration_method", ("MinMax", "Entropy"),
                accuracy_threshold=2.0, kernel_threshold=0.9,
            )

    def test_load_rows_converts_missing_numeric_metrics_to_none(self):
        from quantbench.e3_pilot import CSV_FIELDS

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "pilot_results.csv"
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = __import__("csv").DictWriter(
                    file, fieldnames=CSV_FIELDS
                )
                writer.writeheader()
                writer.writerow({
                    "run_id": "failed",
                    "status": "FAIL",
                    "accuracy_loss_pp": "",
                    "ort_quantized_kernel_coverage": "",
                })
            runner = PilotRunner.__new__(PilotRunner)
            runner.results_path = path

            row = runner._load_rows()[0]

        self.assertIsNone(row["accuracy_loss_pp"])
        self.assertIsNone(row["ort_quantized_kernel_coverage"])

    def test_memory_preflight_requires_worker_limit_plus_free_reserve(self):
        _check_memory_headroom(9 * GIB, 4 * GIB, 5 * GIB)

        with self.assertRaisesRegex(MemoryError, "candidate not started"):
            _check_memory_headroom(8 * GIB, 4 * GIB, 5 * GIB)

    def test_memory_safeguard_arguments_have_conservative_defaults(self):
        args = build_e3_parser().parse_args([])

        self.assertEqual(args.max_worker_memory_gb, 5.0)
        self.assertEqual(args.min_free_memory_gb, 5.0)
        self.assertEqual(args.retry_failed_stage, [])

    def test_failed_candidate_retry_is_limited_to_explicit_stages(self):
        args = build_e3_parser().parse_args([
            "--retry-failed-stage", "qat_learning_rate"
        ])
        runner = PilotRunner.__new__(PilotRunner)
        runner.args = args

        self.assertFalse(runner._retry_failed_stage("calibration_algorithm"))
        self.assertTrue(runner._retry_failed_stage("qat_learning_rate"))

    def test_controller_does_not_rerun_failed_rows_by_default(self):
        failed = {
            "run_id": "ptq-cifar10-resnet18-entropy-n512-u8-rr0",
            "status": "FAIL",
        }
        runner = PilotRunner.__new__(PilotRunner)
        runner.args = SimpleNamespace(retry_failed_stage=[])
        runner.rows = [failed]
        runner.artifacts = Path("results/e3/artifacts")

        with patch("quantbench.e3_pilot.subprocess.Popen") as popen:
            result = runner._run_candidate_in_fresh_process(
                "calibration_algorithm", "resnet18", "cifar10",
                method="Entropy", size=512, act_type="u8",
            )

        self.assertIs(result, failed)
        popen.assert_not_called()

    def test_worker_enables_expandable_cuda_allocator_segments(self):
        with patch.dict(
            "os.environ",
            {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:256"},
            clear=False,
        ):
            environment = _worker_environment()

        self.assertIn(
            "expandable_segments:True",
            environment["PYTORCH_CUDA_ALLOC_CONF"],
        )

    def test_worker_preserves_explicit_expandable_cuda_allocator_setting(self):
        with patch.dict(
            "os.environ",
            {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"},
            clear=False,
        ):
            environment = _worker_environment()

        self.assertEqual(
            environment["PYTORCH_CUDA_ALLOC_CONF"],
            "expandable_segments:False",
        )

    @unittest.skipUnless(
        os.name == "nt", "Windows Job Objects are required by the E3 controller"
    )
    def test_controller_preflight_pauses_without_spawning_worker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runner = PilotRunner.__new__(PilotRunner)
            runner.args = SimpleNamespace(
                data_root="data",
                e2_dir="results/e2",
                out_dir=str(root),
                protocol=str(root / "pilot_protocol.json"),
                opset=17,
                cpu_threads=1,
                calibration_batch_size=8,
                validation_batch_size=4,
                max_accuracy_loss_pp=2.0,
                min_quant_kernel_coverage=0.9,
                max_worker_memory_gb=4.0,
                min_free_memory_gb=5.0,
            )
            runner.artifacts = root / "artifacts"
            runner.rows = []
            runner.state_path = root / "pilot_state.json"

            with patch(
                "quantbench.e3_pilot._available_physical_memory_bytes",
                return_value=8 * GIB,
            ), patch("quantbench.e3_pilot.subprocess.Popen") as popen:
                with self.assertRaisesRegex(
                    MemoryError, "candidate not started"
                ):
                    runner._run_candidate_in_fresh_process(
                        "calibration_algorithm", "resnet18", "cifar10",
                        method="MinMax", size=512, act_type="u8",
                    )

            popen.assert_not_called()
            state = json.loads(
                runner.state_path.read_text(encoding="utf-8")
            )
            self.assertEqual(state["status"], "paused")
            self.assertIsNone(state["active_run_id"])

    def test_candidate_run_ids_are_stable_and_distinct(self):
        minmax_run = PilotRunner._ptq_run_id(
            "cifar10", "resnet18", "MinMax", 512, "u8", False
        )
        entropy_run = PilotRunner._ptq_run_id(
            "cifar10", "resnet18", "Entropy", 512, "u8", False
        )
        qat_run = PilotRunner._qat_run_id("cifar10", "resnet18", 0.001)

        self.assertEqual(
            minmax_run, "ptq-cifar10-resnet18-minmax-n512-u8-rr0"
        )
        self.assertNotEqual(minmax_run, entropy_run)
        self.assertEqual(
            qat_run, "qat-lr0.001-cifar10-resnet18-seed42-epoch1"
        )

    def test_e3_worker_arguments_parse_for_single_candidate(self):
        args = build_e3_parser().parse_args([
            "--worker-run-id",
            "ptq-cifar10-resnet18-minmax-n512-u8-rr0",
            "--worker-job-name", "Local\\QuantbenchE3-test",
            "--worker-stage", "calibration_algorithm",
            "--worker-model", "resnet18",
            "--worker-dataset", "cifar10",
            "--worker-method", "MinMax",
            "--worker-size", "512",
            "--worker-activation-type", "u8",
        ])

        self.assertEqual(args.worker_model, "resnet18")
        self.assertEqual(args.worker_dataset, "cifar10")
        self.assertEqual(args.worker_job_name, "Local\\QuantbenchE3-test")
        self.assertEqual(args.worker_size, 512)
        self.assertFalse(args.worker_reduce_range)

    def test_e3_preprocessing_converts_raw_cifar_to_nchw_batches(self):
        images = np.zeros((3, 32, 32, 3), dtype=np.uint8)

        batch_stream = _prep_batches(images, resolution=32, batch_size=2)
        self.assertIs(iter(batch_stream), batch_stream)
        batches = list(batch_stream)

        self.assertEqual([tuple(batch.shape) for batch in batches], [
            (2, 3, 32, 32),
            (1, 3, 32, 32),
        ])

    def test_candidate_selection_prioritizes_gate_passes(self):
        rows = [
            {
                "calibration_method": "MinMax",
                "status": "PASS",
                "accuracy_loss_pp": 1.0,
                "ort_quantized_kernel_coverage": 0.95,
            },
            {
                "calibration_method": "MinMax",
                "status": "PASS",
                "accuracy_loss_pp": 1.5,
                "ort_quantized_kernel_coverage": 0.99,
            },
            {
                "calibration_method": "Entropy",
                "status": "PASS",
                "accuracy_loss_pp": 0.1,
                "ort_quantized_kernel_coverage": 0.99,
            },
            {
                "calibration_method": "Entropy",
                "status": "DEGRADED",
                "accuracy_loss_pp": 0.3,
                "ort_quantized_kernel_coverage": 0.89,
            },
        ]

        selected, rankings = select_common_candidate(
            rows, "calibration_method", ("MinMax", "Entropy"),
            accuracy_threshold=2.0, kernel_threshold=0.9,
        )

        self.assertEqual(selected, "MinMax")
        self.assertEqual(rankings[0]["pairs_passing_both_gates"], 2)

    def test_candidate_selection_rejects_missing_coverage(self):
        rows = [{
            "runtime_key": "u8-rr0",
            "status": "DEGRADED",
            "accuracy_loss_pp": 0.5,
            "ort_quantized_kernel_coverage": None,
        }]

        self.assertFalse(_gate_result(rows[0], 2.0, 0.9))

    def test_accuracy_gate_accepts_exact_threshold_despite_float_rounding(self):
        row = {
            "status": "DEGRADED",
            "accuracy_loss_pp": 2.0000000000000018,
            "ort_quantized_kernel_coverage": 1.0,
        }

        self.assertTrue(_gate_result(row, 2.0, 0.9))


class MacroF1Tests(unittest.TestCase):
    def test_perfect_predictions_have_unit_macro_f1(self):
        logits = np.eye(3)
        labels = np.arange(3)

        self.assertEqual(macro_f1_from_logits(logits, labels, num_classes=3), 1.0)

    def test_unpredicted_class_contributes_zero_f1(self):
        logits = np.array([[2.0, 0.0], [3.0, 0.0]])
        labels = np.array([0, 1])

        self.assertAlmostEqual(macro_f1_from_logits(logits, labels, num_classes=2), 1 / 3)


class CifarModelTests(unittest.TestCase):
    def test_all_cifar_stems_accept_native_resolution(self):
        import torch

        torch.set_num_threads(1)
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                model = build_model(
                    name, num_classes=10, pretrained=False, cifar_stem=True
                ).eval()
                with torch.inference_mode():
                    logits = model(torch.zeros(1, 3, 32, 32))
                self.assertEqual(tuple(logits.shape), (1, 10))

    def test_all_cifar_stems_keep_final_feature_map_above_one_by_one(self):
        torch = __import__("torch")
        modules = {
            "resnet18": "layer4",
            "mobilenet_v2": "features",
            "shufflenet_v2_x1_0": "conv5",
            "efficientnet_b0": "features",
        }
        torch.set_num_threads(1)
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                model = build_model(
                    name, num_classes=10, pretrained=False, cifar_stem=True
                ).eval()
                captured = {}
                module = getattr(model, modules[name])
                if name in ("mobilenet_v2", "efficientnet_b0"):
                    module = module[-1]

                def capture_shape(*hook_args):
                    captured["shape"] = tuple(hook_args[2].shape)

                handle = module.register_forward_hook(capture_shape)
                with torch.inference_mode():
                    model(torch.zeros(1, 3, 32, 32))
                handle.remove()
                self.assertGreaterEqual(min(captured["shape"][-2:]), 2)

    def test_cifar_stem_rejects_pretrained_weights(self):
        with self.assertRaisesRegex(ValueError, "training from scratch"):
            build_model(
                "resnet18", num_classes=10, pretrained=True, cifar_stem=True
            )


class ProfileConfigurationTests(unittest.TestCase):
    def test_scratch_profile_uses_separate_native_resolution_defaults(self):
        args = build_parser().parse_args(["--profile", "cifar32_scratch"])

        configure_profile(args)

        self.assertEqual(args.resolution, 32)
        self.assertEqual(args.epochs, 40)
        self.assertEqual(args.learning_rate, 0.1)
        self.assertEqual(args.out_dir, "./results/e2_cifar32_scratch")

    def test_existing_profile_keeps_e2_defaults(self):
        args = configure_profile(build_parser().parse_args([]))

        self.assertEqual(args.resolution, 224)
        self.assertEqual(args.epochs, 10)
        self.assertEqual(args.learning_rate, 0.01)
        self.assertEqual(args.out_dir, "./results/e2")


class CompletedRunCompatibilityTests(unittest.TestCase):
    def test_existing_pre_profile_run_is_recognized_as_pretrained224(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)
            summary = {
                "experiment": "E2",
                "dataset": "cifar10",
                "architecture": "resnet18",
                "seed": 42,
                "resolution": 224,
                "split_seed": 42,
                "train_examples": 45000,
                "validation_examples": 5000,
                "test_examples": 10000,
                "epochs": 10,
                "batch_size": 128,
                "optimizer": "SGD",
                "learning_rate": 0.01,
                "momentum": 0.9,
                "weight_decay": 0.0001,
                "best_val_accuracy": 0.9,
                "test_accuracy": 0.9,
                "test_macro_f1": 0.9,
            }
            (run_dir / "run_summary.json").write_text(json.dumps(summary))
            (run_dir / "best_fp32.pt").touch()
            (run_dir / "epoch_metrics.csv").touch()
            args = SimpleNamespace(
                profile="pretrained224",
                resolution=224,
                split_seed=42,
                epochs=10,
                batch_size=128,
                learning_rate=0.01,
                weight_decay=0.0001,
            )

            self.assertTrue(
                is_completed_run(run_dir, "cifar10", "resnet18", 42, args)
            )


if __name__ == "__main__":
    unittest.main()
