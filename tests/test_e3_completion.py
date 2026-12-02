import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quantbench.e3_pilot import PilotRunner, select_common_candidate
from quantbench.models import (
    make_qat_model, make_qat_inference_model, prepare_qat_eval_model,
)
from quantbench.onnx_utils import export_onnx, ort_logits, ort_quantized_kernels
from quantbench.e3_review import audit_rows, require_rows, verify_manifest, align_qat_references


class CompletionTests(unittest.TestCase):
    def test_reference_alignment_preserves_measured_cpu_reference(self):
        source = dict(run_id="same-checkpoint", status="DEGRADED",
                      fp32_validation_accuracy=.849, validation_accuracy=.739,
                      accuracy_delta_pp=-11., accuracy_loss_pp=11.,
                      ort_quantized_kernel_coverage=1.)
        original = [dict(run_id="same-checkpoint", fp32_validation_accuracy=.85)]
        aligned = align_qat_references([source], original)[0]
        self.assertEqual(source["fp32_validation_accuracy"], .849)
        self.assertEqual(aligned["measured_cpu_fp32_validation_accuracy"], .849)
        self.assertEqual(aligned["fp32_validation_accuracy"], .85)
        self.assertAlmostEqual(aligned["accuracy_loss_pp"], 11.1)

    def test_completion_requires_every_candidate_and_rejects_duplicate_ids(self):
        with self.assertRaisesRegex(ValueError, "Missing candidate"):
            require_rows([{"run_id": "a"}], ["a", "b"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            require_rows([{"run_id": "a"}, {"run_id": "a"}], ["a"])

    def test_completion_rejects_metrics_that_disagree_with_status(self):
        row = dict(run_id="candidate", status="PASS",
                   fp32_validation_accuracy=.9, validation_accuracy=.8,
                   accuracy_loss_pp=10., accuracy_delta_pp=-10.,
                   ort_quantized_kernel_coverage=1., ort_quantized_kernels=10,
                   ort_fp32_kernels=0, conversion_or_training_time_sec=1.)
        with self.assertRaisesRegex(ValueError, "Status disagrees"):
            audit_rows([row], 2, .9)

    def test_frozen_manifest_detects_changed_files(self):
        import json
        from quantbench.e3_pilot import _sha256_file
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "selected_settings.json"
            path.write_text(json.dumps({"frozen_for_e4_e5": True}))
            (root / "completion_manifest.json").write_text(json.dumps({
                "files": [{"path": str(path), "sha256": _sha256_file(path)}],
            }))
            verify_manifest(root)
            path.write_text(json.dumps({"frozen_for_e4_e5": False}))
            with self.assertRaisesRegex(ValueError, "Frozen E3 file changed"):
                verify_manifest(root)

    def test_csv_parser_normalizes_every_rows_boolean_and_integer_fields(self):
        import csv
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "rows.csv"
            with path.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["seed", "reduce_range"])
                writer.writeheader()
                writer.writerows([
                    {"seed": "42.0", "reduce_range": "False"},
                    {"seed": "42", "reduce_range": "True"},
                ])
            runner = PilotRunner.__new__(PilotRunner)
            runner.results_path = path
            rows = runner._load_rows()
        self.assertIs(rows[0]["reduce_range"], False)
        self.assertIs(rows[1]["reduce_range"], True)
        self.assertIsInstance(rows[0]["seed"], int)

    def test_qat_ties_use_elapsed_candidate_time(self):
        rows = [dict(key=key, status="DEGRADED", accuracy_loss_pp=1,
                     ort_quantized_kernel_coverage=coverage,
                     conversion_or_training_time_sec=elapsed)
                for key, coverage, elapsed in [("slow", .8, 20), ("fast", .7, 10)]]
        selected, _ = select_common_candidate(
            rows, "key", ["slow", "fast"], 2, .9, tie_breaker="time",
        )
        self.assertEqual(selected, "fast")

    def test_reference_qat_export_folds_bn_and_executes_integer_convolution(self):
        from torchvision.ops import StochasticDepth
        torch.manual_seed(42)
        model = torch.nn.Sequential(
            torch.nn.Conv2d(3, 4, 3, padding=1, bias=False),
            torch.nn.BatchNorm2d(4), torch.nn.ReLU(),
            StochasticDepth(.3, "row"), torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Flatten(), torch.nn.Linear(4, 2),
        )
        qat = make_qat_model(model, 8)
        sample = torch.randn(4, 3, 8, 8)
        qat(sample)
        evaluation = prepare_qat_eval_model(qat)
        with torch.no_grad():
            fake = evaluation(sample).numpy()
            np.testing.assert_array_equal(evaluation(sample).numpy(), fake)
        converted = make_qat_inference_model(qat)
        with tempfile.TemporaryDirectory() as temporary:
            path = str(Path(temporary) / "reference.onnx")
            export_onnx(converted, path, 8, 17)
            import onnx
            ops = {node.op_type for node in onnx.load(path).graph.node}
            self.assertNotIn("BatchNormalization", ops)
            self.assertNotIn("RandomUniformLike", ops)
            actual = ort_logits(path, [sample.numpy()], low_memory=True)
            np.testing.assert_allclose(actual, fake, atol=.02, rtol=.02)
            quantized, fp32 = ort_quantized_kernels(path, temporary, low_memory=True)
            self.assertGreater(quantized, 0)
            self.assertEqual(fp32, 0)


if __name__ == "__main__":
    unittest.main()
