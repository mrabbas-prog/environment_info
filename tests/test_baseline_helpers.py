import sys
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantbench.baseline_data import stratified_split
from quantbench.evaluation import macro_f1_from_logits
from quantbench.models import MODEL_NAMES, build_model
from quantbench.baseline_training import is_completed_run
from quantbench.train_baselines import build_parser, configure_profile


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
