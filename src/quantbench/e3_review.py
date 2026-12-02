"""Audit and freeze the bounded E3 pilot without reading CIFAR test data."""
import argparse
import csv
import datetime
import json
import math
import platform
from importlib.metadata import version
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from .e3_pilot import (
    CALIBRATION_METHODS, CALIBRATION_SIZES, DATASET_NAMES, MODEL_NAMES,
    QAT_BATCH_SIZE, QAT_LEARNING_RATES, QAT_PAIRS, RUNTIME_SETTINGS,
    PilotRunner, _atomic_json, _gate_result, _read_json, _sha256_file,
    select_common_candidate, _calibration_indices,
)


def load_rows(path):
    runner = PilotRunner.__new__(PilotRunner)
    runner.results_path = Path(path)
    return runner._load_rows()


def require_rows(rows, ids):
    by_id = {row["run_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate E3 run IDs are not permitted.")
    missing = set(ids) - by_id.keys()
    if missing:
        raise ValueError(f"Missing candidate outcomes: {sorted(missing)}")
    return [by_id[run_id] for run_id in ids]


def audit_rows(rows, max_loss, min_coverage):
    """Reject incomplete metrics, missing artifacts and inconsistent gates."""
    for row in rows:
        run_id = row["run_id"]
        if row["status"] == "FAIL":
            if not row.get("note"):
                raise ValueError(f"Failure has no recorded reason: {run_id}")
            continue
        if row["status"] not in ("PASS", "DEGRADED"):
            raise ValueError(f"Unfinished candidate: {run_id}")
        for field in ("fp32_validation_accuracy", "validation_accuracy",
                      "accuracy_loss_pp", "accuracy_delta_pp",
                      "ort_quantized_kernel_coverage", "ort_quantized_kernels",
                      "ort_fp32_kernels", "conversion_or_training_time_sec"):
            value = row.get(field)
            if value is None or not math.isfinite(value):
                raise ValueError(f"Missing finite {field}: {run_id}")
        if not (0 <= row["validation_accuracy"] <= 1
                and 0 <= row["fp32_validation_accuracy"] <= 1):
            raise ValueError(f"Invalid accuracy: {run_id}")
        delta = 100 * (row["validation_accuracy"] - row["fp32_validation_accuracy"])
        if (abs(delta - row["accuracy_delta_pp"]) > 1e-8
                or abs(max(0, -delta) - row["accuracy_loss_pp"]) > 1e-8):
            raise ValueError(f"Inconsistent accuracy loss: {run_id}")
        quantized = row["ort_quantized_kernels"]
        total = quantized + row["ort_fp32_kernels"]
        if (total <= 0 or quantized < 0
                or abs(quantized / total - row["ort_quantized_kernel_coverage"]) > 1e-10):
            raise ValueError(f"Inconsistent kernel coverage: {run_id}")
        expected = "PASS" if _gate_result(row, max_loss, min_coverage) else "DEGRADED"
        if row["status"] != expected:
            raise ValueError(f"Status disagrees with frozen gates: {run_id}")
        if not Path(row["artifact_path"]).is_file():
            raise ValueError(f"Missing converted artifact: {run_id}")


def align_qat_references(rows, original, max_loss=2.0, min_coverage=.9):
    """Retain measured CPU references, but rank against the original E3 anchor."""
    references = {row["run_id"]: row["fp32_validation_accuracy"] for row in original}
    aligned = []
    for source in rows:
        row = dict(source)
        if row["status"] != "FAIL":
            reference = references[row["run_id"]]
            row["measured_cpu_fp32_validation_accuracy"] = row["fp32_validation_accuracy"]
            row["fp32_reference_alignment_pp"] = 100 * (reference - row["fp32_validation_accuracy"])
            row["fp32_validation_accuracy"] = reference
            row["accuracy_delta_pp"] = 100 * (row["validation_accuracy"] - reference)
            row["accuracy_loss_pp"] = max(0, -row["accuracy_delta_pp"])
            row["status"] = "PASS" if _gate_result(row, max_loss, min_coverage) else "DEGRADED"
        aligned.append(row)
    return aligned


def reconstruct(rows, corrected, max_loss=2.0, min_coverage=.9):
    pairs = [(model, dataset) for dataset in DATASET_NAMES for model in MODEL_NAMES]
    expected_ids = set()

    def ptq_group(methods, sizes, runtimes):
        ids = [PilotRunner._ptq_run_id(dataset, model, method, size, act, rr)
               for model, dataset in pairs for method in methods
               for size in sizes for act, rr in runtimes]
        expected_ids.update(ids)
        return require_rows(rows, ids)

    algorithms = ptq_group(CALIBRATION_METHODS, [512], [("u8", False)])
    method, method_rankings = select_common_candidate(
        algorithms, "calibration_method", CALIBRATION_METHODS, max_loss, min_coverage,
    )
    sizes = ptq_group([method], CALIBRATION_SIZES, [("u8", False)])
    size, size_rankings = select_common_candidate(
        sizes, "calibration_size", CALIBRATION_SIZES, max_loss, min_coverage,
    )
    runtimes = ptq_group([method], [size], RUNTIME_SETTINGS)
    runtime, runtime_rankings = select_common_candidate(
        runtimes, "runtime_key", [f"{a}-rr{int(r)}" for a, r in RUNTIME_SETTINGS],
        max_loss, min_coverage,
    )
    qat_ids = [PilotRunner._qat_run_id(dataset, model, lr)
               for model, dataset in QAT_PAIRS for lr in QAT_LEARNING_RATES]
    expected_ids.update(qat_ids)
    original_qat = require_rows(rows, qat_ids)
    if {row["run_id"] for row in rows} != expected_ids:
        raise ValueError("Pilot CSV does not match the bounded staged matrix.")
    require_rows(corrected, qat_ids)
    if len(corrected) != len(qat_ids):
        raise ValueError("Corrective inference review must have exactly four outcomes.")
    references = {row["run_id"]: row["fp32_validation_accuracy"] for row in original_qat}
    for row in corrected:
        if (row["status"] != "FAIL"
                and abs(row["fp32_validation_accuracy"] - references[row["run_id"]]) > 1e-12):
            raise ValueError(f"Corrective review changed the FP32 validation reference: {row['run_id']}")
    # The timing tiebreak retains the original measured candidate cost. Re-export
    # time is an implementation check, not a new QAT training budget.
    costs = {row["run_id"]: row["conversion_or_training_time_sec"] for row in original_qat}
    qat = [dict(row, qat_lr_key=str(row["qat_learning_rate"]),
                conversion_or_training_time_sec=costs[row["run_id"]])
           for row in corrected]
    lr, lr_rankings = select_common_candidate(
        qat, "qat_lr_key", [str(lr) for lr in QAT_LEARNING_RATES],
        max_loss, min_coverage, tie_breaker="time",
    )
    selected_ptq = [row for row in runtimes if row["runtime_key"] == runtime]
    selected_qat = [row for row in corrected if row["qat_learning_rate"] == float(lr)]
    act, rr = runtime.split("-rr")
    return {
        "ptq": {
            "calibration_method": method, "calibration_method_rankings": method_rankings,
            "calibration_size": int(size), "calibration_size_rankings": size_rankings,
            "activation_type": act, "reduce_range": bool(int(rr)),
            "runtime_rankings": runtime_rankings, "weight_granularity": "per-channel",
            "calibration_seed": 42 + int(size) * 17,
            "calibration_source": "Fixed split-seed-42 training partition; reuse the same dataset-specific draw across all E4 checkpoint seeds.",
            "pairs_passing_both_gates": sum(r["status"] == "PASS" for r in selected_ptq),
            "pairs_evaluated": len(selected_ptq),
        },
        "qat": {
            "learning_rate": float(lr), "learning_rate_rankings": lr_rankings,
            "epochs": 1, "batch_size": QAT_BATCH_SIZE, "optimizer": "SGD",
            "momentum": .9, "weight_decay": .0001, "scheduler": "constant",
            "optimizer_state": "Fresh SGD state; E2 optimizer state is not restored",
            "augmentation": "Random horizontal flip only; same policy as E2",
            "loss": "cross_entropy",
            "checkpoint_selection": "Validation accuracy among completed extra epochs; a one-epoch budget selects epoch 1",
            "activation_type": "u8", "weight_type": "s8",
            "weight_granularity": "per-channel", "reduce_range": False,
            "export": "FX reference conversion, learned weight QDQ, BN folded, stochastic depth disabled",
            "export_helper": "quantbench.models.make_qat_inference_model",
            "fake_quant_comparison": "Deterministic evaluation copy; CUDA float32 with TF32 disabled when available. Deployed-artifact validation remains ONNX Runtime CPU.",
            "fp32_reference_policy": "Keep the original E3 FP32 accuracy as the common ranking anchor. Preserve the raw CPU re-evaluation in the corrective CSV and measured_cpu_fp32_validation_accuracy fields.",
            "epoch_budget_rationale": "One epoch is the only E3 training budget evaluated. E6 is a later sensitivity study; it cannot retune this main budget after test evaluation.",
            "pairs_passing_both_gates": sum(r["status"] == "PASS" for r in selected_qat),
            "pairs_evaluated": len(selected_qat),
            "continued_fp32_control": "Same E2 checkpoint, seed, 1 extra epoch, batch 16, SGD learning rate, momentum, weight decay, augmentation and constant schedule; omit fake quantization.",
        },
        "selected_ptq_outcomes": selected_ptq,
        "selected_qat_outcomes": selected_qat,
    }


def graph_audit(rows):
    import onnx
    records = []
    for row in rows:
        if row["status"] == "FAIL":
            continue
        model = onnx.load(row["artifact_path"])
        onnx.checker.check_model(model)
        counts = Counter(node.op_type for node in model.graph.node)
        random_nodes = {name: count for name, count in counts.items()
                        if name.startswith(("Random", "Bernoulli", "Dropout"))}
        if random_nodes or counts["BatchNormalization"]:
            raise ValueError(f"Corrected inference graph retains training operations: {row['run_id']}")
        records.append({"run_id": row["run_id"], "op_counts": dict(counts),
                        "random_operations": random_nodes, "batch_norm_nodes": 0})
    return records


def verify_reused_weights(root, rows):
    import torch

    records = []
    for row in rows:
        if row["status"] == "FAIL":
            continue
        source = (root / "artifacts" / row["dataset"] / row["architecture"] /
                  "seed_42" / (row["run_id"] + ".pt"))
        original = torch.load(source, map_location="cpu", weights_only=True)
        copied = torch.load(row["checkpoint_path"], map_location="cpu", weights_only=True)
        left, right = original["state_dict"], copied["state_dict"]
        if left.keys() != right.keys() or any(not torch.equal(left[key], right[key]) for key in left):
            raise ValueError(f"Corrective export changed trained state: {row['run_id']}")
        records.append({"run_id": row["run_id"], "source_checkpoint": str(source),
                        "source_sha256": _sha256_file(source),
                        "state_dict_tensors_identical": len(left)})
        del original, copied, left, right
    return records


def verify_manifest(root):
    manifest = _read_json(root / "completion_manifest.json")
    for record in manifest["files"]:
        path = Path(record["path"])
        if not path.is_file() or _sha256_file(path) != record["sha256"]:
            raise ValueError(f"Frozen E3 file changed or is missing: {path}")
    settings = _read_json(root / "selected_settings.json")
    if not settings.get("frozen_for_e4_e5"):
        raise ValueError("E3 settings are not frozen.")
    return manifest


def write_data_manifest(root, data_root):
    """Materialize deterministic train-only calibration and validation indices."""
    import hashlib
    import numpy as np

    runner = PilotRunner.__new__(PilotRunner)
    runner.args = SimpleNamespace(data_root=str(data_root))
    runner.dataset_cache = {}
    datasets = {}
    for dataset in DATASET_NAMES:
        data = runner._dataset(dataset)  # torchvision train=True only
        train = data["train_indices"]
        val = data["val_indices"]
        if len(train) != 45000 or len(val) != 1000 or np.intersect1d(train, val).size:
            raise ValueError(f"Invalid train/validation partition: {dataset}")
        subsets = {}
        for size in CALIBRATION_SIZES:
            indices = _calibration_indices(data["base"].targets, train,
                                           data["num_classes"], size, 42 + size * 17)
            if len(indices) != size or not np.isin(indices, train).all():
                raise ValueError(f"Calibration is not train-only: {dataset}/{size}")
            subsets[str(size)] = {"seed": 42 + size * 17, "indices": indices.tolist()}
        datasets[dataset] = {
            "split_seed": 42, "validation_subset_seed": 143,
            "training_examples": len(train), "validation_examples": len(val),
            "training_indices_sha256": hashlib.sha256(train.astype("<i8").tobytes()).hexdigest(),
            "validation_indices": val.tolist(), "calibration_subsets": subsets,
        }
        runner.dataset_cache.clear()
        del data
    path = root / "data_manifest.json"
    _atomic_json(path, {"test_data_accessed": False, "datasets": datasets})
    return path


def finalize(root, e2_dir, data_root):
    root, e2_dir = Path(root), Path(e2_dir)
    if (root / "completion_manifest.json").exists():
        return verify_manifest(root)
    rows = load_rows(root / "pilot_results.csv")
    review_dir = root / "qat_inference_review"
    corrected = load_rows(review_dir / "pilot_results.csv")
    protocol = _read_json(root / "pilot_protocol.json")
    amendment = _read_json(review_dir / "review_protocol.json")
    if _sha256_file(root / "pilot_results.csv") != amendment["source_results_sha256"]:
        raise ValueError("Original pilot results changed after correction was registered.")
    audit_rows(rows, 2, .9)
    audit_rows(corrected, 2, .9)
    graphs = graph_audit(corrected)
    reused = verify_reused_weights(root, corrected)
    aligned = align_qat_references(corrected, rows)
    audit_rows(aligned, 2, .9)
    decision = reconstruct(rows, aligned)
    data_manifest = write_data_manifest(root, data_root)
    moment = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5))).isoformat()
    decision.update({
        "experiment_id": "E3", "status": "complete_frozen_with_degraded_conditions",
        "completed_at": moment, "selection_uses": "Fixed 1,000-example validation subset only; no test data loaded or evaluated.",
        "thresholds": {"max_accuracy_loss_pp": 2.0, "min_ort_quantized_kernel_coverage": .9},
        "frozen_for_e4_e5": True, "frozen_for_e7": True,
        "scope": {"checkpoint_seed": 42, "split_seed": 42, "resolution": 224,
                  "profile": "pretrained224", "validation_examples": 1000,
                  "main_training_seeds": [42, 123, 2026],
                  "original_candidate_outcomes": len(rows), "corrective_reexports": len(corrected)},
        "runtime": {"name": "ONNX Runtime", "version": "1.30.0",
                    "provider": "CPUExecutionProvider", "opset": 17,
                    "intra_op_threads": 1, "inter_op_threads": 1,
                    "validation_batch_size": 4, "calibration_batch_size": 8,
                    "execution_mode": "sequential", "cpu_memory_arena": False,
                    "memory_pattern": False},
        "execution": {
            "original_pilot": protocol["resource_safeguards"],
            "qat_inference_review": amendment["memory_policy"],
        },
        "software": {"python": platform.python_version(),
                     **{name: version(name) for name in
                        ("torch", "torchvision", "numpy", "onnx", "onnxruntime")}},
        "caveats": [
            "E3 completion does not mean every model/dataset pair passed the support gates.",
            "Entropy and Percentile each failed on seven pairs under the bounded memory policy; MinMax is the operational selection, not a universal accuracy winner.",
            "EfficientNet-B0 PTQ remains severely degraded on both datasets; preserve and report these outcomes in E4.",
            "Original QAT export outcomes are preserved; corrected reference inference export determines the final QAT ranking.",
            "EfficientNet CPU FP32 re-evaluation was 84.9% versus the original E3 reference of 85.0%. Rankings retain the original 85.0% anchor; raw CPU measurements are preserved. The alignment does not change the selected learning rate or gate labels.",
            "The one-epoch main QAT budget is measured and bounded, not established as optimal. E6 remains a separate 1/3/5/10 epoch sensitivity/cost study.",
            "The QAT screen covers only two pairs at one seed; E5 must report unsupported or degraded results on other pairs explicitly.",
            "Kernel coverage counts optimized graph operators; it does not establish an actual latency speedup.",
            "E9 warm-up, timed iterations, throughput batch and fixed multithread count must be specified separately before benchmarking.",
        ],
    })
    failures = [dict(row, source="original_pilot") for row in rows if row["status"] == "FAIL"]
    failures += [dict(row, source="corrective_export") for row in corrected if row["status"] == "FAIL"]
    failure_path = root / "failure_log.csv"
    with failure_path.open("w", newline="", encoding="utf-8") as file:
        fields = ["run_id", "source", "stage", "dataset", "architecture", "calibration_method", "status", "note"]
        writer = csv.DictWriter(file, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(failures)
    _atomic_json(root / "inference_graph_audit.json", {
        "corrected_graphs": graphs, "trained_checkpoint_reuse": reused,
        "reference_alignment": [{key: row[key] for key in (
            "run_id", "fp32_validation_accuracy", "measured_cpu_fp32_validation_accuracy",
            "fp32_reference_alignment_pp", "accuracy_loss_pp", "status",
        )} for row in aligned if row["status"] != "FAIL"],
    })
    _atomic_json(root / "selected_settings.json", decision)
    protocol["status"] = decision["status"]
    protocol["completed_at"] = moment
    protocol.setdefault("historical_execution_notes", []).extend(
        {"field": key, "value": protocol.pop(key)}
        for key in ("pause_note", "paused_at", "latest_pause_note") if key in protocol
    )
    protocol["completion_review"] = {
        "protocol_amendment": str(review_dir / "review_protocol.json"),
        "settings": str(root / "selected_settings.json"), "main_qat_epochs": 1,
        "main_epoch_policy": decision["qat"]["epoch_budget_rationale"],
        "original_status_counts": dict(Counter(r["status"] for r in rows)),
        "corrected_export_status_counts": dict(Counter(r["status"] for r in corrected)),
        "test_evaluations": 0,
    }
    protocol["status_fields"] = {
        "ptq_selection": decision["ptq"]["calibration_method"],
        "calibration_size_selection": decision["ptq"]["calibration_size"],
        "runtime_selection": {key: decision["ptq"][key] for key in ("activation_type", "reduce_range")},
        "qat_learning_rate_selection": decision["qat"]["learning_rate"],
        "qat_epochs": 1, "frozen_for_e4_e5": True,
    }
    _atomic_json(root / "pilot_protocol.json", protocol)
    review_protocol = _read_json(review_dir / "pilot_protocol.json")
    review_protocol["status"] = "inference_review_complete"
    review_protocol["completed_at"] = moment
    review_protocol["execution_scope"] = "Four re-exports of saved trained checkpoints; ONNX Runtime and FP32 reference validation use CPU. Fake-quant comparison used CPU for the two retained ResNet rows and CUDA float32 for the two EfficientNet rows. Zero additional training and zero test evaluations."
    review_protocol["resource_safeguards"] = amendment["memory_policy"]
    _atomic_json(review_dir / "pilot_protocol.json", review_protocol)
    _atomic_json(root / "pilot_state.json", {
        "status": "complete", "rows": len(rows), "corrective_export_rows": len(corrected),
        "selected_settings": decision, "active_run_id": None,
    })
    lines = ["# E3 completion review", "", f"Frozen at {moment}.", "",
             "Selection used validation data only. No test evaluations were performed.", "",
             f"Original outcomes: {dict(Counter(r['status'] for r in rows))}.",
             f"Corrective inference exports: {dict(Counter(r['status'] for r in corrected))}.", "",
             "## Frozen settings", "",
             f"PTQ: {decision['ptq']['calibration_method']}, {decision['ptq']['calibration_size']} train-only calibration images, per-channel S8 weights, U8 activations, reduce_range={decision['ptq']['reduce_range']}.",
             f"QAT: learning rate {decision['qat']['learning_rate']}, 1 extra epoch, batch 16, SGD momentum 0.9, weight decay 0.0001, constant learning rate. Use the reference inference export helper.", "",
             "Use the same extra epoch, batch size, optimizer, learning rate, schedule and augmentation in the E5 continued-FP32 control.", "",
             "## Selected validation outcomes", "",
             "| Condition | Dataset | Architecture | FP32 accuracy | Converted accuracy | Loss (pp) | Integer kernels | Status |",
             "|---|---|---|---:|---:|---:|---:|---|"]
    for kind, key in [("PTQ", "selected_ptq_outcomes"), ("QAT", "selected_qat_outcomes")]:
        for row in decision[key]:
            if row["status"] == "FAIL":
                lines.append(f"| {kind} | {row['dataset']} | {row['architecture']} | — | — | — | — | FAIL |")
            else:
                lines.append(f"| {kind} | {row['dataset']} | {row['architecture']} | {100*row['fp32_validation_accuracy']:.1f}% | {100*row['validation_accuracy']:.1f}% | {row['accuracy_loss_pp']:.2f} | {100*row['ort_quantized_kernel_coverage']:.2f}% | {row['status']} |")
    lines += ["", "## Interpretation and controls", ""]
    lines += [f"- {note}" for note in decision["caveats"]]
    lines += ["", "The QAT correction reuses the same trained checkpoint for each learning rate. It folds BN and disables captured training-time stochastic depth for inference. Original exports, metrics and failures remain available in pilot_results.csv and pre_completion_snapshot/.", "",
              "The two retained ResNet fake-quant comparisons used CPU. After the first unrecorded EfficientNet comparison exceeded ten minutes, that worker was interrupted and the remaining fake-quant comparisons used CUDA float32 with TF32 disabled. This revision was recorded before any EfficientNet corrective outcome. All converted-model metrics and raw FP32 re-evaluations use CPU on the same validation subset; final rankings retain the original E3 FP32 anchors as described above. No GPU latency comparison is made.", "",
              "E6 follows E5 as an independent budget sensitivity study; it does not choose the already-frozen E5 main budget. E4 and E5 retain all three training seeds. E7 uses seed 42. E9 uses five sessions per artifact/thread setting, all three seeds and two thread settings, for at most 960 sessions.", ""]
    (root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    files = {root / "pilot_results.csv", review_dir / "pilot_results.csv",
             review_dir / "review_protocol.json", root / "selected_settings.json",
             review_dir / "pilot_protocol.json", review_dir / "pilot_state.json",
             root / "pilot_protocol.json", root / "pilot_state.json",
             root / "summary.md", failure_path, root / "inference_graph_audit.json",
             data_manifest}
    files.update(Path(row["artifact_path"]) for row in rows + corrected if row["status"] != "FAIL")
    files.update(Path(row["checkpoint_path"]) for row in corrected if row["status"] != "FAIL")
    for dataset in DATASET_NAMES:
        for model in MODEL_NAMES:
            run_dir = e2_dir / dataset / model / "seed_42"
            files.update([run_dir / "best_fp32.pt", run_dir / "run_summary.json"])
            files.add(root / "artifacts" / dataset / model / "seed_42" / "fp32.onnx")
    for model, dataset in QAT_PAIRS:
        for lr in QAT_LEARNING_RATES:
            files.add(root / "artifacts" / dataset / model / "seed_42" /
                      (PilotRunner._qat_run_id(dataset, model, lr) + ".pt"))
    files.update(Path(__file__).parent / name for name in [
        "e3_pilot.py", "e3_review.py", "models.py", "onnx_utils.py",
        "data.py", "baseline_data.py", "training.py", "evaluation.py",
    ])
    manifest = {"experiment_id": "E3", "completed_at": moment,
                "test_evaluations": 0, "files": [
                    {"path": str(path), "sha256": _sha256_file(path)}
                    for path in sorted(files, key=str)]}
    _atomic_json(root / "completion_manifest.json", manifest)
    verify_manifest(root)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="results/e3")
    parser.add_argument("--e2-dir", default="results/e2")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    manifest = (verify_manifest(Path(args.out_dir)) if args.verify
                else finalize(args.out_dir, args.e2_dir, args.data_root))
    print(f"E3 frozen files verified: {len(manifest['files'])}; no test data evaluated.")


if __name__ == "__main__":
    main()
