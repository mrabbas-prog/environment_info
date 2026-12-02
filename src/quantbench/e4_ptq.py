"""Run the fixed E4 PTQ grid in sequential, memory-limited workers."""
import argparse
import contextlib
import csv
import datetime
import gc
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
from .e3_pilot import (
    GIB, _WindowsMemoryLimitedJob, _available_physical_memory_bytes,
    _atomic_json, _calibration_indices, _prep_batches, _read_json,
    _sha256_file, _verify_worker_job,
)
from .e3_review import verify_manifest
from .evaluation import macro_f1_from_logits
from .models import MODEL_NAMES

SEEDS = (42, 123, 2026)
SUCCESS = ("PASS", "DEGRADED")


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5))).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def run_grid():
    return [dict(run_id=f"E4-{dataset}-{model}-s{seed}", dataset=dataset,
                 architecture=model, seed=seed)
            for dataset in DATASET_NAMES for model in MODEL_NAMES for seed in SEEDS]


def frozen_config(settings):
    if not settings.get("frozen_for_e4_e5"):
        raise ValueError("E4 requires frozen E3 settings.")
    ptq = settings["ptq"]
    expected = {"calibration_method": "MinMax", "calibration_size": 128,
                "weight_granularity": "per-channel", "activation_type": "u8",
                "reduce_range": True, "calibration_seed": 2218}
    if any(ptq.get(k) != v for k, v in expected.items()):
        raise ValueError("E3 PTQ settings differ from the reviewed E4 protocol.")
    if settings["runtime"]["provider"] != "CPUExecutionProvider":
        raise ValueError("E4 deployment target must be ONNX Runtime CPU.")
    return {**expected, "resolution": 224, "opset": settings["runtime"]["opset"],
            "batch_size": settings["runtime"]["validation_batch_size"],
            "calibration_batch_size": settings["runtime"]["calibration_batch_size"],
            "split_seed": 42, "max_validation_loss_pp": 2.0,
            "min_quantized_kernel_coverage": .9}


def validation_status(accuracy, reference_accuracy, coverage, config):
    loss = max(0., 100 * (reference_accuracy - accuracy))
    return ("PASS" if loss <= config["max_validation_loss_pp"] + 1e-9
            and coverage is not None
            and coverage + 1e-12 >= config["min_quantized_kernel_coverage"]
            else "DEGRADED")


def file_record(path):
    path = Path(path)
    return {"path": str(path), "sha256": _sha256_file(path)}


def verify_files(records):
    for record in records:
        path = Path(record["path"])
        if not path.is_file() or _sha256_file(path) != record["sha256"]:
            raise RuntimeError(f"E4 input/output changed or is missing: {path}")


def prepare_protocol(args):
    e3 = Path(args.e3_dir)
    verify_manifest(e3)
    settings = _read_json(e3 / "selected_settings.json")
    config = frozen_config(settings)
    software = {"python": platform.python_version(), **{
        name: importlib.metadata.version(name)
        for name in ("torch", "torchvision", "numpy", "onnx", "onnxruntime")}}
    if software != settings["software"]:
        raise RuntimeError("Use the pinned E3 quantenv environment for E4.")
    inputs = [file_record(e3 / name) for name in
              ("selected_settings.json", "completion_manifest.json", "audits/data_manifest.json")]
    inputs += [file_record(Path(__file__).parent / name) for name in
               ("e4_ptq.py", "e3_pilot.py", "e3_paths.py", "e3_review.py", "models.py",
                "onnx_utils.py", "data.py", "baseline_data.py", "evaluation.py")]
    grid = run_grid()
    for spec in grid:
        directory = Path(args.e2_dir) / spec["dataset"] / spec["architecture"] / f"seed_{spec['seed']}"
        summary = _read_json(directory / "run_summary.json")
        required = {"dataset": spec["dataset"], "architecture": spec["architecture"],
                    "seed": spec["seed"], "resolution": 224, "split_seed": 42,
                    "train_examples": 45000, "validation_examples": 5000,
                    "test_examples": 10000, "epochs": 10}
        if any(summary.get(k) != v for k, v in required.items()) or summary.get("profile", "pretrained224") != "pretrained224":
            raise RuntimeError(f"E2 input does not match the primary protocol: {directory}")
        spec["checkpoint"] = file_record(directory / "best_fp32.pt")
        spec["e2_summary"] = file_record(directory / "run_summary.json")
        spec["fp32_source"] = (file_record(e3 / "artifacts" / spec["dataset"] /
                               spec["architecture"] / "seed_42/fp32.onnx")
                               if spec["seed"] == 42 else None)
    data = Path(args.data_root)
    names = ([f"cifar-10-batches-py/data_batch_{i}" for i in range(1, 6)]
             + ["cifar-10-batches-py/test_batch", "cifar-100-python/train", "cifar-100-python/test"])
    data_files = [file_record(data / name) for name in names]
    scientific = {"experiment": "E4", "config": config, "runs": grid,
                  "software": software, "inputs": inputs, "data_files": data_files}
    protocol = {**scientific, "signature": digest(scientific), "registered_at": now(),
                "source_e3_dir": str(e3), "data_root": str(data),
                "execution": {"worker_cap_gib": args.max_worker_memory_gb,
                              "system_reserve_gib": args.min_free_memory_gb,
                              "workers": 1, "cpu_threads": 1,
                              "reason": "E3 MinMax PTQ peaked near 3.5 GiB for EfficientNet; preserve 3 GiB system memory on the 16 GiB workstation."},
                "controls": {
                    "calibration": "Same frozen 128-image training-only draw for every seed within a dataset.",
                    "validation": "Full fixed 5,000-example validation partition; support gates use matching E2 best-validation accuracy, not test outcomes.",
                    "test": "Only the final frozen configuration; full 10,000-example official test set, evaluated after validation. No tuning on these results.",
                    "paired_outputs": "Store FP32 and PTQ logits, labels and example IDs together for E10. Primary accuracy deltas retain E2 anchors; also report paired ORT CPU deltas.",
                    "recovery": "Commit paired predictions every 64 examples; interruption may replay only the uncommitted tail with the identical frozen configuration.",
                    "timing": "Calibration time covers streamed preprocessing and calibration forward collection. Conversion includes ORT preprocessing/quantization. Evaluation times are not E9 latency benchmarks.",
                    "failures": "Keep failed and degraded runs. Completed failed runs are skipped on resume unless --retry-failed is supplied.",
                }}
    root = Path(args.out_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "protocol.json"
    if path.is_file():
        existing = _read_json(path)
        if existing["signature"] != protocol["signature"]:
            raise RuntimeError("Existing E4 protocol/input hashes differ; preserving the existing experiment.")
        return existing
    if any(root.glob("runs/*/result.json")):
        raise RuntimeError("E4 result files exist without their registered protocol.")
    _atomic_json(path, protocol)
    return protocol


def set_phase(directory, phase, **details):
    _atomic_json(directory / "state.json", {"phase": phase, "updated_at": now(), **details})


def safe_unlink(path, directory):
    path, directory = Path(path).resolve(), Path(directory).resolve()
    if not path.is_relative_to(directory) or path == directory:
        raise RuntimeError(f"Refusing to remove a file outside its E4 run: {path}")
    if path.is_file():
        path.unlink()


def write_result(directory, result):
    result["content_sha256"] = digest({k: v for k, v in result.items() if k != "content_sha256"})
    _atomic_json(directory / "result.json", result)


def paired_metrics(fp32, ptq, labels, classes):
    return {"fp32_accuracy": float((fp32.argmax(1) == labels).mean()),
            "ptq_accuracy": float((ptq.argmax(1) == labels).mean()),
            "fp32_macro_f1": macro_f1_from_logits(fp32, labels, classes),
            "ptq_macro_f1": macro_f1_from_logits(ptq, labels, classes)}


def evaluate_split(directory, split, images, labels, example_ids, fp32_path, ptq_path, config, signature):
    """Stream paired CPU inference, checkpointing committed prediction prefixes."""
    from .onnx_utils import ort_session

    classes = int(labels.max()) + 1
    count = len(labels)
    completed = directory / f"{split}_complete.json"
    destination = directory / f"{split}_predictions.npz"
    if completed.is_file():
        record = _read_json(completed)
        if record["signature"] != signature:
            raise RuntimeError("Saved evaluation belongs to a different E4 configuration.")
        verify_files([record["predictions"]])
        return record
    progress_path = directory / f"{split}_progress.json"
    raw_paths = [directory / f"_{split}_{kind}.npy" for kind in ("fp32", "ptq")]
    start = 0
    previous_elapsed = 0.
    if progress_path.is_file():
        progress = _read_json(progress_path)
        if progress["signature"] != signature or progress["examples"] != count:
            raise RuntimeError("Partial prediction state does not match this E4 evaluation.")
        start, previous_elapsed = progress["next_index"], progress["elapsed_sec"]
        arrays = [np.lib.format.open_memmap(path, mode="r+") for path in raw_paths]
        if any(array.shape != (count, classes) or array.dtype != np.float32 for array in arrays):
            raise RuntimeError("Invalid partial prediction array shape or dtype.")
    else:
        arrays = [np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                           shape=(count, classes)) for path in raw_paths]
    if not 0 <= start <= count:
        raise RuntimeError("Invalid committed prediction index.")
    sessions = [ort_session(str(path), low_memory=True) for path in (fp32_path, ptq_path)]
    names = [session.get_inputs()[0].name for session in sessions]
    started = time.perf_counter()
    checkpoint_index = start
    set_phase(directory, split, completed_examples=start, total_examples=count)
    batch_size = config["batch_size"]
    for index in range(start, count, batch_size):
        end = min(index + batch_size, count)
        batch = next(_prep_batches(images[index:end], batch_size=batch_size))
        for array, session, name in zip(arrays, sessions, names):
            logits = session.run(None, {name: batch})[0]
            if logits.shape != (end-index, classes) or not np.isfinite(logits).all():
                raise RuntimeError("Invalid ONNX output shape or nonfinite logits.")
            array[index:end] = logits
        if end - checkpoint_index >= 64 or end == count:
            for array in arrays:
                array.flush()
            elapsed = previous_elapsed + time.perf_counter() - started
            _atomic_json(progress_path, {"signature": signature, "examples": count,
                                       "next_index": end, "elapsed_sec": elapsed})
            set_phase(directory, split, completed_examples=end, total_examples=count)
            checkpoint_index = end
    elapsed = previous_elapsed + time.perf_counter() - started
    metrics = paired_metrics(arrays[0], arrays[1], labels, classes)
    temporary = destination.with_suffix(".npz.tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(file, fp32_logits=arrays[0], ptq_logits=arrays[1],
                            labels=labels, example_ids=example_ids)
    os.replace(temporary, destination)
    record = {"signature": signature, "predictions": file_record(destination),
              "examples": count, "elapsed_sec": elapsed, **metrics}
    _atomic_json(completed, record)
    for value in arrays:
        value._mmap.close()
    del sessions, arrays
    gc.collect()
    for path in raw_paths:
        safe_unlink(path, directory)
    return record


def worker_run(args, protocol, spec):
    import torch
    from torchvision import datasets
    from .baseline_data import stratified_split
    from .models import build_model
    from .onnx_utils import export_onnx, run_ptq, qdq_coverage, ort_quantized_kernels

    config = protocol["config"]
    directory = Path(args.out_dir) / "runs" / spec["run_id"]
    directory.mkdir(parents=True, exist_ok=True)
    signature = digest({"protocol": protocol["signature"], "run": spec["run_id"]})
    set_phase(directory, "verify_inputs")
    verify_files(protocol["inputs"] + [spec["checkpoint"], spec["e2_summary"]])
    verify_files([r for r in protocol["data_files"]
                  if ("cifar-10-batches-py" in Path(r["path"]).parts) == (spec["dataset"] == "cifar10")])
    summary = _read_json(spec["e2_summary"]["path"])
    dataset_type = datasets.CIFAR10 if spec["dataset"] == "cifar10" else datasets.CIFAR100
    classes = NUM_CLASSES[spec["dataset"]]
    base = dataset_type(protocol["data_root"], train=True, download=False)
    train_indices, val_indices = stratified_split(base.targets, classes, 5000 // classes, 42)
    manifest = _read_json(Path(protocol["source_e3_dir"]) / "audits/data_manifest.json")["datasets"][spec["dataset"]]
    if hashlib.sha256(train_indices.astype('<i8').tobytes()).hexdigest() != manifest["training_indices_sha256"]:
        raise RuntimeError("Training partition differs from E3.")
    indices = _calibration_indices(base.targets, train_indices, classes,
                                   config["calibration_size"], config["calibration_seed"])
    if indices.tolist() != manifest["calibration_subsets"][str(config["calibration_size"])]["indices"]:
        raise RuntimeError("Calibration draw differs from frozen E3 indices.")
    val_images = np.ascontiguousarray(base.data[val_indices])
    val_labels = np.asarray(base.targets, dtype=np.int64)[val_indices]
    calibration_images = np.ascontiguousarray(base.data[indices])
    del base
    conversion_path = directory / "conversion.json"
    ptq_path = directory / "int8_ptq.onnx"
    if conversion_path.is_file():
        conversion = _read_json(conversion_path)
        if conversion["signature"] != signature:
            raise RuntimeError("Saved PTQ conversion has incompatible input hashes.")
        verify_files(conversion["files"])
        fp32_path = Path(conversion["fp32_path"])
    else:
        set_phase(directory, "export_fp32")
        started = time.perf_counter()
        if spec["fp32_source"]:
            verify_files([spec["fp32_source"]])
            fp32_path = Path(spec["fp32_source"]["path"])
            export_time = 0.
        else:
            checkpoint = torch.load(spec["checkpoint"]["path"], map_location="cpu", weights_only=True)
            if (checkpoint.get("model") != spec["architecture"] or checkpoint.get("dataset") != spec["dataset"]
                    or checkpoint.get("seed") != spec["seed"] or checkpoint.get("epoch") != summary["best_epoch"]):
                raise RuntimeError("E2 checkpoint metadata does not match its registered run.")
            torch.manual_seed(spec["seed"])
            model = build_model(spec["architecture"], classes, pretrained=False)
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            fp32_path = directory / "fp32.onnx"
            export_onnx(model, str(fp32_path), 224, config["opset"])
            del model, checkpoint
            gc.collect()
            export_time = time.perf_counter() - started
        timings = {"calibration_time_sec": 0., "calibration_passes": 0}

        def calibration_batches():
            began = time.perf_counter()
            yield from _prep_batches(calibration_images, batch_size=config["calibration_batch_size"])
            timings["calibration_time_sec"] += time.perf_counter() - began
            timings["calibration_passes"] += 1

        set_phase(directory, "calibrate_and_quantize")
        began = time.perf_counter()
        notes = run_ptq(str(fp32_path), str(ptq_path), calibration_batches,
                        per_channel=True, reduce_range=config["reduce_range"],
                        act_type=config["activation_type"], tmp_dir=str(directory),
                        calibrate_method=config["calibration_method"])
        conversion_time = time.perf_counter() - began
        quantized, fp32 = ort_quantized_kernels(str(ptq_path), str(directory), low_memory=True)
        total, qdq_quantized = qdq_coverage(str(ptq_path))
        conversion = {"signature": signature, "fp32_path": str(fp32_path),
                      "ptq_path": str(ptq_path), "files": [file_record(fp32_path), file_record(ptq_path)],
                      "export_time_sec": export_time, "ptq_conversion_time_sec": conversion_time,
                      **timings, "ort_quantized_kernels": quantized, "ort_fp32_kernels": fp32,
                      "ort_quantized_kernel_coverage": quantized/(quantized+fp32) if quantized+fp32 else None,
                      "qdq_coverage": qdq_quantized/total if total else None,
                      "fp32_onnx_bytes": fp32_path.stat().st_size,
                      "ptq_onnx_bytes": ptq_path.stat().st_size, "notes": notes}
        _atomic_json(conversion_path, conversion)
        for filename in ("_preprocessed.onnx", "_ort_optimized.onnx"):
            safe_unlink(directory / filename, directory)
    del calibration_images
    validation = evaluate_split(directory, "validation", val_images, val_labels, val_indices,
                                fp32_path, ptq_path, config, signature)
    status = validation_status(validation["ptq_accuracy"], summary["best_val_accuracy"],
                               conversion["ort_quantized_kernel_coverage"], config)
    del val_images, val_labels
    gc.collect()
    # The artifact and its validation outcome are fixed before test examples load.
    set_phase(directory, "load_final_test", validation_status=status)
    test = dataset_type(protocol["data_root"], train=False, download=False)
    if len(test) != 10000:
        raise RuntimeError("Expected the complete 10,000-example CIFAR test set.")
    labels = np.asarray(test.targets, dtype=np.int64)
    evaluation = evaluate_split(directory, "test", test.data, labels, np.arange(10000),
                                fp32_path, ptq_path, config, signature)
    result = {"experiment": "E4", "run_id": spec["run_id"], "dataset": spec["dataset"],
              "architecture": spec["architecture"], "seed": spec["seed"], "signature": signature,
              "completed_at": now(), "status": status, "checkpoint": spec["checkpoint"],
              "config": config, "conversion": conversion, "validation": validation, "test": evaluation,
              "e2_validation_accuracy": summary["best_val_accuracy"],
              "e2_test_accuracy": summary["test_accuracy"],
              "validation_accuracy_loss_pp": max(0., 100*(summary["best_val_accuracy"]-validation["ptq_accuracy"])),
              "test_accuracy_delta_vs_e2_pp": 100*(evaluation["ptq_accuracy"]-summary["test_accuracy"]),
              "paired_ort_test_accuracy_delta_pp": 100*(evaluation["ptq_accuracy"]-evaluation["fp32_accuracy"])}
    result["outputs"] = conversion["files"] + [validation["predictions"], evaluation["predictions"],
                                               file_record(conversion_path), file_record(directory / "validation_complete.json"),
                                               file_record(directory / "test_complete.json")]
    write_result(directory, result)
    set_phase(directory, "complete", status=status)
    print(f"[{status}] {spec['run_id']} test_accuracy={evaluation['ptq_accuracy']:.4f}", flush=True)
    return result


def read_result(root, spec, protocol, verify=True):
    path = root / "runs" / spec["run_id"] / "result.json"
    if not path.is_file():
        return None
    result = _read_json(path)
    if result.get("content_sha256") != digest({k: v for k, v in result.items() if k != "content_sha256"}):
        raise RuntimeError(f"Saved E4 result contents changed: {path}")
    expected = digest({"protocol": protocol["signature"], "run": spec["run_id"]})
    if result.get("signature") != expected:
        raise RuntimeError(f"Saved result has different E4 inputs: {path}")
    if result.get("status") not in (*SUCCESS, "FAIL"):
        raise RuntimeError(f"Unfinished result document: {path}")
    if verify and result["status"] in SUCCESS:
        verify_files(result["outputs"])
    return result


def write_reports(root, protocol):
    records = root / "records"
    records.mkdir(exist_ok=True)
    results = [read_result(root, spec, protocol, verify=False) for spec in protocol["runs"]]
    results = [r for r in results if r is not None]
    fields = ("run_id", "dataset", "architecture", "seed", "status",
              "validation_accuracy", "validation_macro_f1", "validation_accuracy_loss_pp",
              "fp32_test_accuracy", "e2_test_accuracy", "test_accuracy", "test_macro_f1",
              "test_accuracy_delta_vs_e2_pp", "paired_ort_test_accuracy_delta_pp",
              "ort_quantized_kernel_coverage", "qdq_coverage", "fp32_onnx_bytes", "ptq_onnx_bytes",
              "calibration_time_sec", "ptq_conversion_time_sec", "export_time_sec",
              "validation_time_sec", "test_time_sec", "worker_peak_memory_bytes", "artifact_path", "note")
    temporary = records / "e4_summary.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for r in results:
            conversion, val, test = r.get("conversion", {}), r.get("validation", {}), r.get("test", {})
            usage = root / "runs" / r["run_id"] / "resource_usage.json"
            resource = _read_json(usage) if usage.is_file() else {}
            row = {k: r.get(k) for k in fields}
            row.update({k: conversion.get(k) for k in fields if k in conversion})
            row.update(validation_accuracy=val.get("ptq_accuracy"), validation_macro_f1=val.get("ptq_macro_f1"),
                       fp32_test_accuracy=test.get("fp32_accuracy"), test_accuracy=test.get("ptq_accuracy"),
                       test_macro_f1=test.get("ptq_macro_f1"), validation_time_sec=val.get("elapsed_sec"),
                       test_time_sec=test.get("elapsed_sec"), artifact_path=conversion.get("ptq_path"),
                       worker_peak_memory_bytes=resource.get("peak_process_memory_bytes"), note=r.get("error", ""))
            writer.writerow(row)
    os.replace(temporary, records / "e4_summary.csv")
    attempts = records / "attempts.jsonl"
    failed = []
    if attempts.is_file():
        failed = [json.loads(line) for line in attempts.read_text(encoding="utf-8").splitlines()
                  if line.strip() and json.loads(line).get("outcome") == "FAIL"]
    with (records / "failure_log.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["run_id", "completed_at", "exit_code", "error"])
        writer.writeheader()
        for r in failed:
            writer.writerow({k: r.get(k) for k in writer.fieldnames})
    counts = {status: sum(r["status"] == status for r in results) for status in (*SUCCESS, "FAIL")}
    text = ["# E4 main PTQ", "", f"Completed outcomes: {len(results)}/24. Counts: {counts}.", "",
            "Fixed E3 settings: MinMax, 128 train-only images, calibration seed 2218, per-channel S8 weights, U8 activations, reduce_range=True.", "",
            "Support labels use validation accuracy loss <=2 pp against the exact E2 checkpoint and >=90% optimized quantized Conv/Gemm kernels. Test outcomes never select settings.", "",
            "Detailed results: records/e4_summary.csv. Paired validation/test logits, labels and example IDs are saved under runs/<run_id>/ for E10. Evaluation time is not an E9 latency measurement.", ""]
    (root / "summary.md").write_text("\n".join(text), encoding="utf-8")
    return counts


def controller_state(root, protocol, status, **details):
    counts = write_reports(root, protocol)
    _atomic_json(root / "state.json", {"status": status, "updated_at": now(),
                 "controller_pid": os.getpid(), "planned_runs": 24,
                 "completed_runs": sum(counts.values()), "counts": counts, **details})


@contextlib.contextmanager
def controller_lock(root):
    import msvcrt
    with (root / "controller.lock").open("a+b") as file:
        if file.tell() == 0:
            file.write(b"0")
            file.flush()
        file.seek(0)
        try:
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("An E4 controller already owns this output directory.") from error
        try:
            yield
        finally:
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


def controller(args, protocol):
    if os.name != "nt":
        raise OSError("E4 requires Windows Job Objects; refusing to run without a hard memory cap.")
    root = Path(args.out_dir)
    with controller_lock(root):
        if (root / "completion_manifest.json").is_file():
            verify_files(_read_json(root / "completion_manifest.json")["files"])
            print("E4 is complete; frozen outputs verified.", flush=True)
            return
        controller_state(root, protocol, "running", active_run_id=None)
        for spec in protocol["runs"]:
            existing = read_result(root, spec, protocol)
            if existing and (existing["status"] != "FAIL" or not args.retry_failed):
                print(f"[REUSE {existing['status']}] {spec['run_id']}", flush=True)
                continue
            cap = int(args.max_worker_memory_gb * GIB)
            reserve = int(args.min_free_memory_gb * GIB)
            available = _available_physical_memory_bytes()
            while available < cap + reserve:
                controller_state(root, protocol, "waiting_for_memory", active_run_id=spec["run_id"],
                                 available_memory_bytes=available, required_memory_bytes=cap+reserve)
                print(f"[WAIT MEMORY] {spec['run_id']}: {available/GIB:.2f} GiB free; need {(cap+reserve)/GIB:.2f}", flush=True)
                time.sleep(10)
                available = _available_physical_memory_bytes()
            directory = root / "runs" / spec["run_id"]
            directory.mkdir(parents=True, exist_ok=True)
            if existing:
                history = directory / "history"
                history.mkdir(exist_ok=True)
                destination = history / f"result_{time.time_ns()}.json"
                (directory / "result.json").rename(destination)
            job_name = f"Local\\QuantbenchE4-{uuid.uuid4().hex}"
            command = [sys.executable, str(Path(__file__).resolve().parents[2]/"e4_main_ptq.py"),
                       "--out-dir", str(root), "--worker-run-id", spec["run_id"],
                       "--worker-job-name", job_name, "--max-worker-memory-gb", str(args.max_worker_memory_gb),
                       "--min-free-memory-gb", str(args.min_free_memory_gb)]
            memory_stop = False
            print(f"[WORKER START] {spec['run_id']}", flush=True)
            with (directory / "worker.log").open("a", encoding="utf-8") as log:
                log.write(f"\nE4 attempt started {now()}\n"); log.flush()
                with _WindowsMemoryLimitedJob(cap, job_name) as job:
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                               creationflags=_WindowsMemoryLimitedJob.CREATE_SUSPENDED | 0x00004000)
                    job.assign_and_resume(process)
                    last_phase = None
                    while True:
                        try:
                            exit_code = process.wait(timeout=5)
                            break
                        except subprocess.TimeoutExpired:
                            if _available_physical_memory_bytes() < reserve:
                                memory_stop = True
                                job.terminate(); exit_code = process.wait()
                                break
                            state_path = directory / "state.json"
                            progress = _read_json(state_path) if state_path.is_file() else {}
                            controller_state(root, protocol, "running", active_run_id=spec["run_id"],
                                             worker_pid=process.pid, worker_cap_bytes=cap,
                                             system_reserve_bytes=reserve, progress=progress)
                            phase = progress.get("phase")
                            if phase != last_phase:
                                print(f"[PHASE] {spec['run_id']} {phase}", flush=True)
                                last_phase = phase
                    peak = job.peak_process_memory_bytes()
            usage = {"process_id": process.pid, "exit_code": exit_code,
                     "peak_process_memory_bytes": peak, "worker_cap_bytes": cap,
                     "system_reserve_bytes": reserve, "completed_at": now()}
            _atomic_json(directory / "resource_usage.json", usage)
            if memory_stop:
                controller_state(root, protocol, "paused_memory_reserve", active_run_id=None,
                                 interrupted_run_id=spec["run_id"], resource_usage=usage)
                print("E4 stopped to preserve the system-memory reserve; rerun the command to resume saved progress.", flush=True)
                return
            result = read_result(root, spec, protocol)
            if result is None:
                tail = (directory / "worker.log").read_text(encoding="utf-8", errors="replace")[-1600:]
                result = {"experiment": "E4", **{k: spec[k] for k in ("run_id", "dataset", "architecture", "seed")},
                          "signature": digest({"protocol": protocol["signature"], "run": spec["run_id"]}),
                          "status": "FAIL", "completed_at": now(),
                          "error": f"Worker exited with code {exit_code} without a completed result. {tail}"}
                write_result(directory, result)
            event = {"run_id": spec["run_id"], "completed_at": now(), "outcome": result["status"],
                     "exit_code": exit_code, "error": result.get("error", ""), **usage}
            with (root / "records/attempts.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(event)+"\n")
            print(f"[WORKER EXIT] {spec['run_id']} {result['status']}; peak={peak/GIB:.2f} GiB", flush=True)
            controller_state(root, protocol, "running", active_run_id=None)
        counts = write_reports(root, protocol)
        status = "complete_with_failures" if counts["FAIL"] else "complete"
        controller_state(root, protocol, status, active_run_id=None)
        files = [root / "protocol.json", root / "records/e4_summary.csv", root / "records/failure_log.csv"]
        for spec in protocol["runs"]:
            result = read_result(root, spec, protocol)
            files.append(root / "runs" / spec["run_id"] / "result.json")
            files.extend(Path(r["path"]) for r in result.get("outputs", []))
        _atomic_json(root / "completion_manifest.json", {"experiment": "E4", "status": status,
                     "completed_at": now(), "signature": protocol["signature"],
                     "files": [file_record(p) for p in sorted(set(files), key=str)]})
        print(f"E4 finished: {counts}", flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--e2-dir", default="results/e2")
    parser.add_argument("--e3-dir", default="results/e3")
    parser.add_argument("--out-dir", default="results/e4")
    parser.add_argument("--max-worker-memory-gb", type=float, default=4.)
    parser.add_argument("--min-free-memory-gb", type=float, default=3.)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--status", action="store_true", help="Print saved controller progress without starting a worker.")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--worker-run-id", help=argparse.SUPPRESS)
    parser.add_argument("--worker-job-name", help=argparse.SUPPRESS)
    return parser


def main():
    args = build_parser().parse_args()
    if args.status:
        path = Path(args.out_dir) / "state.json"
        print(json.dumps(_read_json(path) if path.is_file() else {"status": "not_started"}, indent=2))
        return
    if (not np.isfinite(args.max_worker_memory_gb) or args.max_worker_memory_gb <= 0
            or not np.isfinite(args.min_free_memory_gb) or args.min_free_memory_gb <= 0):
        raise ValueError("Memory cap and reserve must be finite positive GiB values.")
    if args.worker_run_id:
        _verify_worker_job(args.worker_job_name, int(args.max_worker_memory_gb * GIB))
        if _available_physical_memory_bytes() < args.min_free_memory_gb * GIB:
            raise MemoryError("E4 worker will not load libraries below the system-memory reserve.")
        print(f"E4 worker verified its Job Object: cap={args.max_worker_memory_gb:g} GiB, reserve={args.min_free_memory_gb:g} GiB.", flush=True)
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        protocol = _read_json(Path(args.out_dir) / "protocol.json")
        spec = next(r for r in protocol["runs"] if r["run_id"] == args.worker_run_id)
        try:
            worker_run(args, protocol, spec)
        except Exception as error:
            traceback.print_exc()
            result = {"experiment": "E4", **{k: spec[k] for k in ("run_id", "dataset", "architecture", "seed")},
                      "signature": digest({"protocol": protocol["signature"], "run": spec["run_id"]}),
                      "status": "FAIL", "completed_at": now(), "error": f"{type(error).__name__}: {error}"}
            write_result(Path(args.out_dir)/"runs"/spec["run_id"], result)
        return
    protocol = prepare_protocol(args)
    if args.prepare_only:
        path = Path(args.out_dir) / "state.json"
        if not path.is_file():
            _atomic_json(path, {"status": "prepared", "planned_runs": 24,
                               "completed_runs": 0, "registered_at": protocol["registered_at"]})
        print(f"E4 registered: {len(protocol['runs'])} runs; signature {protocol['signature']}")
        return
    try:
        controller(args, protocol)
    except BaseException as error:
        # Do not replace the active owner's state if a second controller was refused.
        if "already owns" not in str(error):
            controller_state(Path(args.out_dir), protocol, "paused_error", active_run_id=None,
                             error=f"{type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
