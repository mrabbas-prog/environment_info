import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quantbench.e4_ptq import (
    digest, evaluate_split, file_record, frozen_config, read_result, run_grid,
    validation_status, write_result,
)


class E4Tests(unittest.TestCase):
    def test_grid_covers_every_registered_checkpoint_once(self):
        grid = run_grid()
        self.assertEqual(len(grid), 24)
        self.assertEqual(len({r['run_id'] for r in grid}), 24)
        self.assertEqual({r['seed'] for r in grid}, {42, 123, 2026})
        self.assertEqual(len({(r['dataset'], r['architecture']) for r in grid}), 8)

    def test_unfrozen_or_changed_quantization_configuration_is_rejected(self):
        settings = {'frozen_for_e4_e5': True,
                    'ptq': dict(calibration_method='MinMax', calibration_size=128,
                                weight_granularity='per-channel', activation_type='u8',
                                reduce_range=True, calibration_seed=2218),
                    'runtime': dict(provider='CPUExecutionProvider', opset=17,
                                    validation_batch_size=4, calibration_batch_size=8)}
        self.assertEqual(frozen_config(settings)['calibration_seed'], 2218)
        settings['ptq']['reduce_range'] = False
        with self.assertRaisesRegex(ValueError, 'differ'):
            frozen_config(settings)
        settings['frozen_for_e4_e5'] = False
        with self.assertRaisesRegex(ValueError, 'frozen'):
            frozen_config(settings)

    def test_support_requires_both_validation_gates(self):
        config = dict(max_validation_loss_pp=2., min_quantized_kernel_coverage=.9)
        self.assertEqual(validation_status(.88, .90, 1., config), 'PASS')
        self.assertEqual(validation_status(.88, .90, .89, config), 'DEGRADED')
        self.assertEqual(validation_status(.87, .90, 1., config), 'DEGRADED')

    def test_completed_results_detect_edited_metrics_and_changed_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); spec = {'run_id': 'example'}; protocol = {'signature': 'fixed'}
            directory = root/'runs/example'; directory.mkdir(parents=True)
            output = directory/'output.bin'; output.write_bytes(b'original')
            result = dict(signature=digest({'protocol': 'fixed', 'run': 'example'}),
                          status='PASS', outputs=[file_record(output)], test_accuracy=.9)
            write_result(directory, result)
            self.assertEqual(read_result(root, spec, protocol)['test_accuracy'], .9)
            output.write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError, 'changed'):
                read_result(root, spec, protocol)
            result['test_accuracy'] = 1.
            (directory/'result.json').write_text(json.dumps(result))
            with self.assertRaisesRegex(RuntimeError, 'contents changed'):
                read_result(root, spec, protocol)

    def test_interrupted_paired_evaluation_resumes_at_committed_prefix(self):
        calls = []
        failing = [True]

        class Session:
            def __init__(self, name): self.name = name
            def get_inputs(self): return [SimpleNamespace(name='input')]
            def run(self, _, feed):
                ids = feed['input'][:, 0, 0, 0].astype(int)
                calls.extend((self.name, int(i)) for i in ids)
                if self.name == 'ptq' and failing[0] and ids[0] >= 64:
                    raise RuntimeError('simulated interruption')
                return [np.eye(2, dtype=np.float32)[ids % 2]]

        images = np.zeros((70, 1, 1, 3), dtype=np.uint8)
        images[:, 0, 0, 0] = np.arange(70)
        labels = np.arange(70, dtype=np.int64) % 2
        with tempfile.TemporaryDirectory() as temporary, patch(
                'quantbench.onnx_utils.ort_session', side_effect=lambda path, **_: Session(path)), patch(
                'quantbench.e4_ptq._prep_batches', side_effect=lambda images, **_: iter([images])):
            directory = Path(temporary)
            args = (directory, 'test', images, labels, np.arange(70), 'fp32', 'ptq', {'batch_size': 2}, 'fixed')
            with self.assertRaisesRegex(RuntimeError, 'simulated'):
                evaluate_split(*args)
            self.assertEqual(json.loads((directory/'test_progress.json').read_text())['next_index'], 64)
            calls.clear(); failing[0] = False
            result = evaluate_split(*args)
            self.assertEqual({i for _, i in calls}, set(range(64, 70)))
            self.assertEqual(result['ptq_accuracy'], 1.)
            with np.load(directory/'test_predictions.npz') as saved:
                np.testing.assert_array_equal(saved['labels'], labels)
                np.testing.assert_array_equal(saved['example_ids'], np.arange(70))
            calls.clear()
            self.assertEqual(evaluate_split(*args), result)
            self.assertFalse(calls)
            self.assertFalse(list(directory.glob('_test_*.npy')))


if __name__ == '__main__':
    unittest.main()
