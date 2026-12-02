"""Run E7a's frozen PTQ calibration-size by weight-granularity sweep."""
import argparse
import contextlib
import csv
import ctypes
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np

from .data import DATASET_NAMES, NUM_CLASSES
from .e3_pilot import (GIB, _WindowsMemoryLimitedJob, _available_physical_memory_bytes,
    _atomic_json, _calibration_indices, _prep_batches, _read_json, _sha256_file,
    _verify_worker_job)
from .e3_review import verify_manifest as verify_e3_manifest
from .e4_ptq import (evaluate_split, file_record, safe_unlink, set_phase,
    validation_status, verify_files, write_result)
from .models import MODEL_NAMES

CALIBRATION_SIZES = (128, 512, 2048)
GRANULARITIES = ("per-tensor", "per-channel")
DRAW_SEEDS = (2218, 2219, 2220, 2221, 2222)
SUCCESS = ("PASS", "DEGRADED")


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5))).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def index_hash(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def _set_below_normal_priority():
    if os.name != "nt":
        raise OSError("E7a requires Windows Job Objects for worker memory limits.")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.SetPriorityClass.restype = ctypes.c_int
    if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000):
        raise ctypes.WinError(ctypes.get_last_error())


def _atomic_indices_manifest(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def run_grid():
    rows = []
    for dataset in DATASET_NAMES:
        for architecture in MODEL_NAMES:
            pair_id = f"{dataset}-{architecture}-s42"
            for size in CALIBRATION_SIZES:
                for draw_seed in DRAW_SEEDS:
                    for granularity in GRANULARITIES:
                        run_id = (f"E7a-{dataset}-{architecture}-s42-n{size}-"
                                  f"d{draw_seed}-{granularity}")
                        rows.append({"run_id": run_id, "pair_id": pair_id,
                            "dataset": dataset, "architecture": architecture, "seed": 42,
                            "calibration_size": size, "draw_seed": draw_seed,
                            "weight_granularity": granularity,
                            "subset_key": f"{dataset}:{size}:{draw_seed}"})
    return rows


def _calibration_manifest(args):
    from torchvision import datasets
    from .baseline_data import stratified_split

    manifest = _read_json(Path(args.e3_dir) / "audits/data_manifest.json")
    subsets = {}
    for dataset in DATASET_NAMES:
        dataset_type = datasets.CIFAR10 if dataset == "cifar10" else datasets.CIFAR100
        base = dataset_type(args.data_root, train=True, download=False)
        classes = NUM_CLASSES[dataset]
        train_indices, _ = stratified_split(base.targets, classes, 5000 // classes, 42)
        expected = manifest["datasets"][dataset]["training_indices_sha256"]
        if index_hash(train_indices) != expected:
            raise RuntimeError(f"E7a training split differs from frozen E3 split for {dataset}.")
        for size in CALIBRATION_SIZES:
            for seed in DRAW_SEEDS:
                indices = _calibration_indices(base.targets, train_indices, classes, size, seed)
                key = f"{dataset}:{size}:{seed}"
                subsets[key] = {"dataset": dataset, "size": size, "draw_seed": seed,
                    "indices": indices.tolist(), "indices_sha256": index_hash(indices),
                    "labels_sha256": hashlib.sha256(
                        np.asarray(base.targets, dtype="<i8")[indices].tobytes()).hexdigest(),
                    "source": "E2/E3 training partition only; stratified without replacement"}
        del base
    return {"experiment": "E7a", "split_seed": 42, "draw_seeds": list(DRAW_SEEDS),
            "calibration_sizes": list(CALIBRATION_SIZES), "subsets": subsets}


def prepare_protocol(args):
    e3 = Path(args.e3_dir)
    verify_e3_manifest(e3)
    settings = _read_json(e3 / "selected_settings.json")
    if not settings.get("frozen_for_e7"):
        raise RuntimeError("E7a requires the reviewed, frozen E3 settings.")
    software = {"python": platform.python_version(), **{
        name: importlib.metadata.version(name)
        for name in ("torch", "torchvision", "numpy", "onnx", "onnxruntime")}}
    if software != settings["software"]:
        raise RuntimeError("Run E7a with the E3-pinned quantenv environment.")
    ptq = settings["ptq"]
    expected = {"calibration_method": "MinMax", "activation_type": "u8",
        "reduce_range": True, "calibration_seed": 2218}
    if any(ptq.get(key) != value for key, value in expected.items()):
        raise RuntimeError("E7a non-swept PTQ settings differ from frozen E3 settings.")
    if settings["runtime"]["provider"] != "CPUExecutionProvider":
        raise RuntimeError("E7a requires the frozen ONNX Runtime CPU provider.")

    root = Path(args.out_dir)
    root.mkdir(parents=True, exist_ok=True)
    subset_path = root / "audits/calibration_subsets.json"
    subset_payload = _calibration_manifest(args)
    if subset_path.is_file():
        existing = _read_json(subset_path)
        if digest(existing) != digest(subset_payload):
            raise RuntimeError("Existing E7a calibration subsets differ; preserving them.")
    else:
        _atomic_indices_manifest(subset_path, subset_payload)

    source = Path(__file__).parent
    inputs = [file_record(e3 / name) for name in (
        "selected_settings.json", "completion_manifest.json", "audits/data_manifest.json")]
    inputs += [file_record(source / name) for name in (
        "e7a_ptq.py", "e3_pilot.py", "e3_review.py", "e4_ptq.py", "models.py",
        "onnx_utils.py", "data.py", "baseline_data.py", "evaluation.py")]
    inputs += [file_record(Path(__file__).resolve().parents[2] / "e7a_main_ptq.py")]
    inputs.append(file_record(subset_path))
    specs = run_grid()
    for spec in specs:
        run_dir = Path(args.e2_dir) / spec["dataset"] / spec["architecture"] / "seed_42"
        summary_path = run_dir / "run_summary.json"
        summary = _read_json(summary_path)
        required = {"experiment": "E2", "dataset": spec["dataset"],
            "architecture": spec["architecture"], "seed": 42, "resolution": 224,
            "split_seed": 42, "train_examples": 45000, "validation_examples": 5000,
            "test_examples": 10000, "epochs": 10}
        if any(summary.get(key) != value for key, value in required.items()) or summary.get("profile", "pretrained224") != "pretrained224":
            raise RuntimeError(f"E7a requires the matching primary E2 checkpoint: {run_dir}")
        spec["checkpoint"] = file_record(run_dir / "best_fp32.pt")
        spec["e2_summary"] = file_record(summary_path)
        fp32 = e3 / "artifacts" / spec["dataset"] / spec["architecture"] / "seed_42/fp32.onnx"
        spec["fp32_source"] = file_record(fp32)
        subset = subset_payload["subsets"][spec["subset_key"]]
        spec["calibration_indices_sha256"] = subset["indices_sha256"]

    data = Path(args.data_root)
    names = ([f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6)]
        + ["cifar-10-batches-py/test_batch", "cifar-100-python/train", "cifar-100-python/test"])
    data_files = [file_record(data / name) for name in names]
    config = {"pairs": [{"dataset": d, "architecture": m, "seed": 42}
                        for d in DATASET_NAMES for m in MODEL_NAMES],
        "calibration_sizes": list(CALIBRATION_SIZES), "draw_seeds": list(DRAW_SEEDS),
        "granularities": list(GRANULARITIES), "runs": len(specs),
        "calibration_method": "MinMax", "activation_type": "u8", "weight_type": "s8",
        "reduce_range": True, "resolution": 224, "split_seed": 42,
        "weight_granularity_is_the_only_quantization_change": True,
        "batch_size": settings["runtime"]["validation_batch_size"],
        "calibration_batch_size": settings["runtime"]["calibration_batch_size"],
        "opset": settings["runtime"]["opset"], "provider": "CPUExecutionProvider",
        "validation_thresholds": settings["thresholds"],
        "calibration_sampling": "Five independent per-class stratified draws per dataset and size; each draw reused across both granularities and all architectures for the dataset.",
        "selection_policy": "All 240 preregistered conditions are reported; calibration settings are not selected using test results.",
        "test_policy": "Each fixed condition is evaluated once on the official test set after conversion and validation; test metrics are report-only.",
        "paired_outputs": "Store FP32 and PTQ logits with labels and original example IDs for E10.",
        "protocol_basis": "E3 frozen MinMax, U8 activations, reduce_range=True, resolution 224; only calibration size and weight granularity vary."}
    scientific = {"experiment": "E7a", "config": config, "runs": specs,
                  "software": software, "inputs": inputs, "data_files": data_files}
    protocol = {**scientific, "signature": digest(scientific), "registered_at": now(),
        "source_e3_dir": str(e3), "data_root": str(data),
        "counts": {"pairs": 8, "sizes": 3, "draws_per_size": 5,
                   "granularities": 2, "total_runs": 240},
        "execution": {"workers": 1, "worker_cap_gib": args.max_worker_memory_gb,
            "system_reserve_gib": args.min_free_memory_gb,
            "minimum_free_memory_before_start_gib": args.max_worker_memory_gb + args.min_free_memory_gb,
            "process_priority": "below normal", "cpu_threads": 1,
            "reason": "Sequential Windows Job Object workers; 4 GiB hard cap based on E4 measured peak below 2.82 GiB; preserve 5 GiB system RAM."}}
    protocol_path = root / "protocol.json"
    if protocol_path.is_file():
        existing = _read_json(protocol_path)
        if existing.get("signature") != protocol["signature"]:
            raise RuntimeError("Existing E7a protocol differs; preserving existing outputs.")
        return existing
    if any(root.glob("runs/*/result.json")):
        raise RuntimeError("E7a result files exist without a registered protocol.")
    _atomic_json(protocol_path, protocol)
    _atomic_json(root / "state.json", {"status": "prepared", "training_started": False,
        "planned_runs": len(specs), "completed_runs": 0, "updated_at": now()})
    (root / "README.md").write_text(
        "# E7a PTQ calibration size and granularity\n\nProtocol prepared; no conversion has started. See `protocol.json`.\n",
        encoding="utf-8")
    return protocol


def _verify_registered_files(records):
    verify_files(records)


def worker_run(args, protocol, spec):
    import gc
    import torch
    from torchvision import datasets
    from .baseline_data import stratified_split
    from .e3_pilot import _read_json
    from .onnx_utils import run_ptq, qdq_coverage, ort_quantized_kernels

    root = Path(args.out_dir)
    directory = root / "runs" / spec["run_id"]
    directory.mkdir(parents=True, exist_ok=True)
    signature = digest({"protocol": protocol["signature"], "run": spec["run_id"]})
    set_phase(directory, "verify_inputs")
    verify_files(protocol["inputs"] + protocol["data_files"] +
                 [spec["checkpoint"], spec["e2_summary"], spec["fp32_source"]])
    if _available_physical_memory_bytes() < args.min_free_memory_gb * GIB:
        raise MemoryError("E7a worker refused to load data below the RAM reserve.")

    summary = _read_json(spec["e2_summary"]["path"])
    dataset_type = datasets.CIFAR10 if spec["dataset"] == "cifar10" else datasets.CIFAR100
    classes = NUM_CLASSES[spec["dataset"]]
    base = dataset_type(protocol["data_root"], train=True, download=False)
    train_indices, val_indices = stratified_split(base.targets, classes, 5000 // classes, 42)
    split_manifest = _read_json(Path(protocol["source_e3_dir"]) / "audits/data_manifest.json")
    if index_hash(train_indices) != split_manifest["datasets"][spec["dataset"]]["training_indices_sha256"]:
        raise RuntimeError("E7a training partition differs from E2/E3.")
    subset_payload = _read_json(root / "audits/calibration_subsets.json")["subsets"][spec["subset_key"]]
    indices = np.asarray(subset_payload["indices"], dtype=np.int64)
    if index_hash(indices) != spec["calibration_indices_sha256"]:
        raise RuntimeError("E7a calibration index hash mismatch.")
    expected = _calibration_indices(base.targets, train_indices, classes,
                                   spec["calibration_size"], spec["draw_seed"])
    if not np.array_equal(indices, expected) or not np.isin(indices, train_indices).all():
        raise RuntimeError("E7a calibration subset is not the registered train-only draw.")
    labels_all = np.asarray(base.targets, dtype=np.int64)
    val_images = np.ascontiguousarray(base.data[val_indices])
    val_labels = labels_all[val_indices]
    calibration_images = np.ascontiguousarray(base.data[indices])
    del base, labels_all
    fp32_path = Path(spec["fp32_source"]["path"])
    ptq_path = directory / "int8_ptq.onnx"
    conversion_path = directory / "conversion.json"
    config = protocol["config"]
    if conversion_path.is_file():
        conversion = _read_json(conversion_path)
        if conversion.get("signature") != signature:
            raise RuntimeError("Saved E7a conversion belongs to different inputs.")
        verify_files(conversion["files"])
    else:
        timings = {"calibration_time_sec": 0., "calibration_passes": 0}
        def batches():
            started = time.perf_counter()
            yield from _prep_batches(calibration_images, batch_size=config["calibration_batch_size"])
            timings["calibration_time_sec"] += time.perf_counter() - started
            timings["calibration_passes"] += 1
        set_phase(directory, "calibrate_and_quantize", calibration_size=spec["calibration_size"],
                  weight_granularity=spec["weight_granularity"], draw_seed=spec["draw_seed"])
        started = time.perf_counter()
        notes = run_ptq(str(fp32_path), str(ptq_path), batches,
            per_channel=spec["weight_granularity"] == "per-channel",
            reduce_range=config["reduce_range"], act_type=config["activation_type"],
            tmp_dir=str(directory), calibrate_method=config["calibration_method"])
        conversion_time = time.perf_counter() - started
        quantized, fp32 = ort_quantized_kernels(str(ptq_path), str(directory), low_memory=True)
        total, qdq_quantized = qdq_coverage(str(ptq_path))
        conversion = {"signature": signature, "fp32_path": str(fp32_path),
            "files": [file_record(fp32_path), file_record(ptq_path)],
            "calibration_size": spec["calibration_size"], "draw_seed": spec["draw_seed"],
            "calibration_indices_sha256": spec["calibration_indices_sha256"],
            "weight_granularity": spec["weight_granularity"],
            "calibration_time_sec": timings["calibration_time_sec"],
            "calibration_passes": timings["calibration_passes"],
            "ptq_conversion_time_sec": conversion_time,
            "ort_quantized_kernels": quantized, "ort_fp32_kernels": fp32,
            "ort_quantized_kernel_coverage": quantized / (quantized + fp32) if quantized + fp32 else None,
            "qdq_nodes": total, "qdq_quantized_nodes": qdq_quantized,
            "qdq_coverage": qdq_quantized / total if total else None,
            "fp32_onnx_bytes": fp32_path.stat().st_size,
            "ptq_onnx_bytes": ptq_path.stat().st_size, "notes": notes}
        _atomic_json(conversion_path, conversion)
        for filename in ("_preprocessed.onnx", "_ort_optimized.onnx"):
            safe_unlink(directory / filename, directory)
    del calibration_images
    validation = evaluate_split(directory, "validation", val_images, val_labels, val_indices,
        fp32_path, ptq_path, {"batch_size": config["batch_size"]}, signature)
    loss = max(0., 100 * (summary["best_val_accuracy"] - validation["ptq_accuracy"]))
    status = validation_status(validation["ptq_accuracy"], summary["best_val_accuracy"],
        conversion["ort_quantized_kernel_coverage"], {
            "max_validation_loss_pp": protocol["config"]["validation_thresholds"]["max_accuracy_loss_pp"],
            "min_quantized_kernel_coverage": protocol["config"]["validation_thresholds"]["min_ort_quantized_kernel_coverage"]})
    del val_images, val_labels
    gc.collect()
    set_phase(directory, "load_final_test", validation_status=status)
    test_base = dataset_type(protocol["data_root"], train=False, download=False)
    if len(test_base) != 10000:
        raise RuntimeError("Expected the complete 10,000-example official test set.")
    test_labels = np.asarray(test_base.targets, dtype=np.int64)
    test = evaluate_split(directory, "test", test_base.data, test_labels, np.arange(10000),
        fp32_path, ptq_path, {"batch_size": config["batch_size"]}, signature)
    result = {"experiment": "E7a", **{k: spec[k] for k in (
        "run_id", "pair_id", "dataset", "architecture", "seed", "calibration_size",
        "draw_seed", "weight_granularity")}, "signature": signature, "status": status,
        "completed_at": now(), "checkpoint": spec["checkpoint"], "fp32_source": spec["fp32_source"],
        "calibration_indices_sha256": spec["calibration_indices_sha256"],
        "config": config, "conversion": conversion, "validation": validation, "test": test,
        "e2_validation_accuracy": summary["best_val_accuracy"],
        "e2_test_accuracy": summary["test_accuracy"], "validation_accuracy_loss_pp": loss,
        "test_accuracy_delta_vs_e2_pp": 100 * (test["ptq_accuracy"] - summary["test_accuracy"]),
        "paired_ort_test_accuracy_delta_pp": 100 * (test["ptq_accuracy"] - test["fp32_accuracy"])}
    result["outputs"] = [file_record(ptq_path), file_record(conversion_path),
        validation["predictions"], test["predictions"],
        file_record(directory / "validation_complete.json"), file_record(directory / "test_complete.json")]
    write_result(directory, result)
    set_phase(directory, "complete", status=status)
    print(f"[{status}] {spec['run_id']} val={validation['ptq_accuracy']:.4f} test={test['ptq_accuracy']:.4f}", flush=True)
    return result


def read_result(root, spec, protocol, verify=True):
    path = root / "runs" / spec["run_id"] / "result.json"
    if not path.is_file():
        return None
    result = _read_json(path)
    if result.get("content_sha256") != digest({k: v for k, v in result.items() if k != "content_sha256"}):
        raise RuntimeError(f"E7a result checksum mismatch: {path}")
    if result.get("signature") != digest({"protocol": protocol["signature"], "run": spec["run_id"]}):
        raise RuntimeError(f"E7a result protocol mismatch: {path}")
    if result.get("status") not in (*SUCCESS, "FAIL"):
        raise RuntimeError(f"E7a invalid result status: {path}")
    if verify and result["status"] in SUCCESS:
        verify_files(result["outputs"])
    return result


def reports(root, protocol):
    results = [read_result(root, spec, protocol, verify=False) for spec in protocol["runs"]]
    results = [r for r in results if r is not None]
    fields = ("run_id", "pair_id", "dataset", "architecture", "seed", "calibration_size",
        "draw_seed", "weight_granularity", "status", "validation_accuracy", "validation_macro_f1",
        "validation_accuracy_loss_pp", "fp32_test_accuracy", "e2_test_accuracy", "test_accuracy",
        "test_macro_f1", "test_accuracy_delta_vs_e2_pp", "paired_ort_test_accuracy_delta_pp",
        "ort_quantized_kernel_coverage", "qdq_coverage", "calibration_time_sec",
        "ptq_conversion_time_sec", "artifact_bytes", "artifact_path")
    records = root / "records"
    records.mkdir(parents=True, exist_ok=True)
    temp = records / "e7a_summary.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            c, v, t = r.get("conversion", {}), r.get("validation", {}), r.get("test", {})
            row = {k: r.get(k) for k in fields}
            row.update(validation_accuracy=v.get("ptq_accuracy"), validation_macro_f1=v.get("ptq_macro_f1"),
                fp32_test_accuracy=t.get("fp32_accuracy"), test_accuracy=t.get("ptq_accuracy"),
                test_macro_f1=t.get("ptq_macro_f1"), ort_quantized_kernel_coverage=c.get("ort_quantized_kernel_coverage"),
                qdq_coverage=c.get("qdq_coverage"), calibration_time_sec=c.get("calibration_time_sec"),
                ptq_conversion_time_sec=c.get("ptq_conversion_time_sec"), artifact_bytes=c.get("ptq_onnx_bytes"),
                artifact_path=c.get("files", [{}, {}])[-1].get("path"))
            writer.writerow(row)
    os.replace(temp, records / "e7a_summary.csv")
    counts = {k: sum(r["status"] == k for r in results) for k in (*SUCCESS, "FAIL")}
    lines = ["# E7a PTQ calibration size and granularity", "",
        f"Completed conditions: {len(results)}/240. Outcomes: {counts}.", "",
        "The fixed 240-condition sweep crosses eight model/dataset pairs, three calibration sizes, five independent stratified training-only draws per size, and per-tensor/per-channel weights. Each draw is reused across granularities and architectures for its dataset.", "",
        "All configurations are preregistered. Validation metrics determine the support-gate labels; test metrics are report-only and do not select settings.", "",
        "| Calibration size | Granularity | Completed | PASS | DEGRADED | FAIL | Mean validation accuracy loss (pp) | Mean test accuracy |", "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for size in CALIBRATION_SIZES:
        for gran in GRANULARITIES:
            group = [r for r in results if r["calibration_size"] == size and r["weight_granularity"] == gran]
            mean_loss = np.mean([r["validation_accuracy_loss_pp"] for r in group]) if group else float("nan")
            mean_test = np.mean([r["test"]["ptq_accuracy"] for r in group]) * 100 if group else float("nan")
            lines.append(f"| {size} | {gran} | {len(group)} | {sum(r['status']=='PASS' for r in group)} | {sum(r['status']=='DEGRADED' for r in group)} | {sum(r['status']=='FAIL' for r in group)} | {mean_loss:.3f} | {mean_test:.2f}% |")
    lines += ["", "Detailed run-level metrics: `records/e7a_summary.csv`. Paired FP32/PTQ predictions and calibration index manifests are preserved under `runs/` and `audits/`.", ""]
    (root / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return counts


def controller_state(root, protocol, status, **details):
    counts = reports(root, protocol)
    _atomic_json(root / "state.json", {"status": status, "updated_at": now(),
        "controller_pid": os.getpid(), "planned_runs": 240,
        "completed_runs": sum(counts.values()), "counts": counts, **details})


@contextlib.contextmanager
def controller_lock(root):
    import msvcrt
    with (root / "controller.lock").open("a+b") as f:
        if f.tell() == 0:
            f.write(b"0"); f.flush()
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("An E7a controller already owns this output directory.") from error
        try:
            yield
        finally:
            f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def controller(args, protocol):
    if os.name != "nt":
        raise OSError("E7a requires Windows Job Objects; refusing to run without a hard memory cap.")
    _set_below_normal_priority()
    root = Path(args.out_dir)
    with controller_lock(root):
        manifest_path = root / "completion_manifest.json"
        if manifest_path.is_file():
            manifest = _read_json(manifest_path)
            if manifest.get("signature") != protocol["signature"]:
                raise RuntimeError("E7a completion manifest protocol mismatch.")
            verify_files(manifest["files"])
            print("E7a is complete; frozen outputs verified.", flush=True)
            return
        controller_state(root, protocol, "running", active_run_id=None)
        for spec in protocol["runs"]:
            existing = read_result(root, spec, protocol)
            if existing and (existing["status"] != "FAIL" or not args.retry_failed):
                continue
            cap, reserve = int(args.max_worker_memory_gb * GIB), int(args.min_free_memory_gb * GIB)
            free = _available_physical_memory_bytes()
            while free < cap + reserve:
                controller_state(root, protocol, "waiting_for_memory", active_run_id=spec["run_id"],
                    available_memory_bytes=free, required_memory_bytes=cap + reserve)
                print(f"[WAIT MEMORY] {spec['run_id']}: RAM {free/GIB:.2f}/{(cap+reserve)/GIB:.2f} GiB", flush=True)
                time.sleep(10)
                free = _available_physical_memory_bytes()
            directory = root / "runs" / spec["run_id"]
            directory.mkdir(parents=True, exist_ok=True)
            if existing:
                history = directory / "history"; history.mkdir(exist_ok=True)
                (directory / "result.json").replace(history / f"result_{time.time_ns()}.json")
            job_name = f"Local\\QuantbenchE7a-{uuid.uuid4().hex}"
            command = [sys.executable, str(Path(__file__).resolve().parents[2] / "e7a_main_ptq.py"),
                "--out-dir", str(root), "--worker-run-id", spec["run_id"], "--worker-job-name", job_name,
                "--max-worker-memory-gb", str(args.max_worker_memory_gb),
                "--min-free-memory-gb", str(args.min_free_memory_gb)]
            env = os.environ.copy()
            tmp = str(root / "runtime_tmp"); Path(tmp).mkdir(parents=True, exist_ok=True)
            env["TEMP"] = tmp; env["TMP"] = tmp
            stopped = False
            with (directory / "worker.log").open("a", encoding="utf-8") as log:
                log.write(f"\nE7a attempt started {now()}\n"); log.flush()
                with _WindowsMemoryLimitedJob(cap, job_name) as job:
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                        creationflags=_WindowsMemoryLimitedJob.CREATE_SUSPENDED | 0x00004000)
                    job.assign_and_resume(process)
                    last_phase = None
                    while True:
                        try:
                            exit_code = process.wait(timeout=5); break
                        except subprocess.TimeoutExpired:
                            free = _available_physical_memory_bytes()
                            if free < reserve:
                                stopped = True; job.terminate(); exit_code = process.wait(); break
                            try: phase = _read_json(directory / "state.json")
                            except (OSError, json.JSONDecodeError): phase = {}
                            controller_state(root, protocol, "running", active_run_id=spec["run_id"],
                                worker_pid=process.pid, worker_cap_bytes=cap,
                                system_reserve_bytes=reserve, progress=phase)
                            if phase.get("phase") != last_phase:
                                print(f"[PHASE] {spec['run_id']} {phase.get('phase')}", flush=True)
                                last_phase = phase.get("phase")
                    peak = job.peak_process_memory_bytes()
            usage = {"process_id": process.pid, "exit_code": exit_code,
                "peak_process_memory_bytes": peak, "worker_cap_bytes": cap,
                "system_reserve_bytes": reserve, "completed_at": now()}
            _atomic_json(directory / "resource_usage.json", usage)
            if stopped:
                controller_state(root, protocol, "paused_memory_reserve", active_run_id=None,
                    interrupted_run_id=spec["run_id"], resource_usage=usage)
                return
            result = read_result(root, spec, protocol)
            if result is None:
                tail = (directory / "worker.log").read_text(encoding="utf-8", errors="replace")[-1600:]
                result = {"experiment": "E7a", **{k: spec[k] for k in ("run_id", "pair_id", "dataset", "architecture", "seed", "calibration_size", "draw_seed", "weight_granularity")},
                    "signature": digest({"protocol": protocol["signature"], "run": spec["run_id"]}),
                    "status": "FAIL", "completed_at": now(),
                    "error": f"Worker exit {exit_code} without a result. {tail}"}
                write_result(directory, result)
            attempts = root / "records/attempts.jsonl"; attempts.parent.mkdir(parents=True, exist_ok=True)
            with attempts.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"run_id": spec["run_id"], "outcome": result["status"], **usage}) + "\n")
            print(f"[WORKER EXIT] {spec['run_id']} {result['status']}; peak={peak/GIB:.2f} GiB", flush=True)
        counts = reports(root, protocol)
        status = "complete_with_failures" if counts["FAIL"] else "complete"
        files = [root / "protocol.json", root / "audits/calibration_subsets.json",
                 root / "records/e7a_summary.csv", root / "summary.md"]
        for spec in protocol["runs"]:
            result = read_result(root, spec, protocol)
            if result is None:
                raise RuntimeError(f"Missing E7a run result {spec['run_id']}.")
            files.append(root / "runs" / spec["run_id"] / "result.json")
            files.extend(Path(item["path"]) for item in result.get("outputs", []))
            usage = root / "runs" / spec["run_id"] / "resource_usage.json"
            if usage.is_file(): files.append(usage)
        _atomic_json(manifest_path, {"experiment": "E7a", "status": status,
            "completed_at": now(), "signature": protocol["signature"],
            "files": [file_record(path) for path in sorted(set(files), key=str)]})
        controller_state(root, protocol, status, active_run_id=None)
        print(f"E7a finished: {counts}", flush=True)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", default="data")
    p.add_argument("--e2-dir", default="results/e2")
    p.add_argument("--e3-dir", default="results/e3")
    p.add_argument("--out-dir", default="results/e7a")
    p.add_argument("--max-worker-memory-gb", type=float, default=4.)
    p.add_argument("--min-free-memory-gb", type=float, default=5.)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--status", action="store_true")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--worker-run-id", help=argparse.SUPPRESS)
    p.add_argument("--worker-job-name", help=argparse.SUPPRESS)
    return p


def main():
    args = build_parser().parse_args()
    root = Path(args.out_dir)
    if args.status:
        print(json.dumps(_read_json(root / "state.json") if (root / "state.json").is_file()
            else {"status": "prepared" if (root / "protocol.json").is_file() else "not_started"}, indent=2))
        return
    if min(args.max_worker_memory_gb, args.min_free_memory_gb) <= 0:
        raise ValueError("Worker memory cap and free-RAM reserve must be positive.")
    if args.worker_run_id:
        protocol = _read_json(root / "protocol.json")
        spec = next((s for s in protocol["runs"] if s["run_id"] == args.worker_run_id), None)
        if spec is None:
            raise ValueError("Worker run ID is not registered in the E7a protocol.")
        _verify_worker_job(args.worker_job_name, int(args.max_worker_memory_gb * GIB))
        if _available_physical_memory_bytes() < args.min_free_memory_gb * GIB:
            raise MemoryError("E7a worker started below its system-memory reserve.")
        _set_below_normal_priority()
        import torch
        torch.set_num_threads(1); torch.set_num_interop_threads(1)
        directory = root / "runs" / spec["run_id"]
        try:
            worker_run(args, protocol, spec)
        except Exception as error:
            traceback.print_exc()
            result = {"experiment": "E7a", **{k: spec[k] for k in (
                "run_id", "pair_id", "dataset", "architecture", "seed", "calibration_size",
                "draw_seed", "weight_granularity")},
                "signature": digest({"protocol": protocol["signature"], "run": spec["run_id"]}),
                "status": "FAIL", "completed_at": now(),
                "error": f"{type(error).__name__}: {str(error)[:700]}"}
            write_result(directory, result)
            raise
        return
    protocol = prepare_protocol(args)
    if args.prepare_only:
        print(f"E7a protocol prepared: {len(protocol['runs'])} runs; no PTQ conversions started.", flush=True)
        return
    controller(args, protocol)


if __name__ == "__main__":
    main()
