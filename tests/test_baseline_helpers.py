import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantbench.train_baselines import macro_f1_from_logits, stratified_split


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


if __name__ == "__main__":
    unittest.main()
