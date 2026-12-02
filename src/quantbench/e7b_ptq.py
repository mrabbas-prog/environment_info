"""Run E7b's fixed-size PTQ calibration-algorithm comparison."""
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

CALIBRATION_METHODS = ("MinMax", "Entropy", "Percentile")
CALIBRATION_SIZE = 128
DRAW_SEED = 2218
GRANULARITY = "per-channel"
SUCCESS = ("PASS", "DEGRADED")


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5))).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def index_hash(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def _set_below_normal_priority():
    if os.name != "nt":
        raise OSError("E7b requires Windows Job Objects for worker memory limits.")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.SetPriorityClass.restype = ctypes.c_int
    if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000):
        raise ctypes.WinError(ctypes.get_last_error())


def run_grid():
    return [{"run_id": f"E7b-{dataset}-{arch}-s42-{method.lower()}",
        "pair_id": f"{dataset}-{arch}-s42", "dataset": dataset,
        "architecture": arch, "seed": 42, "calibration_method": method,
        "calibration_size": CALIBRATION_SIZE, "draw_seed": DRAW_SEED,
        "weight_granularity": GRANULARITY,
        "subset_key": f"{dataset}:{CALIBRATION_SIZE}:{DRAW_SEED}"}
        for dataset in DATASET_NAMES for arch in MODEL_NAMES for method in CALIBRATION_METHODS]


def _validate_e7a_selection(e7a_dir):
    manifest = _read_json(e7a_dir / "completion_manifest.json")
    if manifest.get("status") != "complete":
        raise RuntimeError("E7b requires complete E7a outputs.")
    verify_files(manifest["files"])
    rows = list(csv.DictReader((e7a_dir / "records/e7a_summary.csv").open(encoding="utf-8-sig")))
    if len(rows) != 240 or any(r["status"] not in SUCCESS for r in rows):
        raise RuntimeError("E7b requires all 240 E7a rows to be finalized.")
    ranking = []
    for size in (128, 512, 2048):
        for granularity in ("per-tensor", "per-channel"):
            group = [r for r in rows if int(r["calibration_size"]) == size
                     and r["weight_granularity"] == granularity]
            passes = sum(r["status"] == "PASS" for r in group)
            mean_loss = sum(float(r["validation_accuracy_loss_pp"]) for r in group) / len(group)
            coverage = sum(float(r["ort_quantized_kernel_coverage"]) for r in group) / len(group)
            ranking.append((-passes, mean_loss, -coverage, size, granularity))
    best = min(ranking)
    if best[3:] != (CALIBRATION_SIZE, GRANULARITY):
        raise RuntimeError(f"E7a validation ranking changed; registered E7b setting is stale: {best[3:]}")
    return manifest, ranking


def prepare_protocol(args):
    e3, e7a = Path(args.e3_dir), Path(args.e7a_dir)
    verify_e3_manifest(e3)
    e7a_manifest, ranking = _validate_e7a_selection(e7a)
    settings = _read_json(e3 / "selected_settings.json")
    if not settings.get("frozen_for_e7"):
        raise RuntimeError("E7b requires the reviewed, frozen E3 settings.")
    software = {"python": platform.python_version(), **{
        name: importlib.metadata.version(name)
        for name in ("torch", "torchvision", "numpy", "onnx", "onnxruntime")}}
    if software != settings["software"]:
        raise RuntimeError("Run E7b with the E3-pinned quantenv environment.")
    ptq = settings["ptq"]
    expected = {"activation_type": "u8", "reduce_range": True,
                "weight_granularity": "per-channel"}
    if any(ptq.get(k) != v for k, v in expected.items()):
        raise RuntimeError("E7b's fixed non-algorithm settings differ from frozen E3.")
    if settings["runtime"]["provider"] != "CPUExecutionProvider":
        raise RuntimeError("E7b requires the frozen ONNX Runtime CPU provider.")

    subset_path = e7a / "audits/calibration_subsets.json"
    subset_payload = _read_json(subset_path)
    for dataset in DATASET_NAMES:
        subset = subset_payload["subsets"][f"{dataset}:{CALIBRATION_SIZE}:{DRAW_SEED}"]
        if subset["size"] != CALIBRATION_SIZE or subset["draw_seed"] != DRAW_SEED:
            raise RuntimeError("E7a shared calibration subset metadata mismatch.")
        if index_hash(subset["indices"]) != subset["indices_sha256"]:
            raise RuntimeError("E7a shared calibration subset hash mismatch.")

    root = Path(args.out_dir); root.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).parent
    inputs = [file_record(e3 / n) for n in (
        "selected_settings.json", "completion_manifest.json", "audits/data_manifest.json")]
    inputs += [file_record(e7a / n) for n in (
        "completion_manifest.json", "protocol.json", "summary.md", "records/e7a_summary.csv",
        "audits/calibration_subsets.json")]
    inputs += [file_record(source / n) for n in (
        "e7b_ptq.py", "e7a_ptq.py", "e3_pilot.py", "e3_review.py", "e4_ptq.py",
        "models.py", "onnx_utils.py", "data.py", "baseline_data.py", "evaluation.py")]
    inputs.append(file_record(Path(__file__).resolve().parents[2] / "e7b_main_ptq.py"))
    specs = run_grid()
    for spec in specs:
        run_dir = Path(args.e2_dir) / spec["dataset"] / spec["architecture"] / "seed_42"
        summary_path = run_dir / "run_summary.json"
        summary = _read_json(summary_path)
        required = {"experiment": "E2", "dataset": spec["dataset"],
            "architecture": spec["architecture"], "seed": 42, "resolution": 224,
            "split_seed": 42, "train_examples": 45000, "validation_examples": 5000,
            "test_examples": 10000, "epochs": 10}
        if any(summary.get(k) != v for k, v in required.items()) or summary.get("profile", "pretrained224") != "pretrained224":
            raise RuntimeError(f"E7b requires the matching primary E2 checkpoint: {run_dir}")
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
    config = {"calibration_methods": list(CALIBRATION_METHODS), "calibration_size": CALIBRATION_SIZE,
        "draw_seed": DRAW_SEED, "weight_granularity": GRANULARITY,
        "activation_type": "u8", "weight_type": "s8", "reduce_range": True,
        "resolution": 224, "split_seed": 42,
        "batch_size": settings["runtime"]["validation_batch_size"],
        "calibration_batch_size": settings["runtime"]["calibration_batch_size"],
        "opset": settings["runtime"]["opset"], "provider": "CPUExecutionProvider",
        "validation_thresholds": settings["thresholds"],
        "fixed_subset_policy": "Use E7a's first preregistered 128-image draw (seed 2218), train-only and identical across MinMax, Entropy, and Percentile for each dataset.",
        "selection_policy": "All 24 preregistered conditions are reported; choose algorithms using validation results only.",
        "test_policy": "Each fixed condition is evaluated once on the official test set after validation; test metrics are report-only.",
        "paired_outputs": "Store FP32 and PTQ logits with labels and original example IDs for E10.",
        "protocol_basis": "E3 frozen U8/S8, per-channel weights, reduce_range=True; E7a validation-ranked size 128; only calibration algorithm varies."}
    scientific = {"experiment": "E7b", "config": config, "runs": specs,
                  "software": software, "inputs": inputs, "data_files": data_files}
    protocol = {**scientific, "signature": digest(scientific), "registered_at": now(),
        "source_e3_dir": str(e3), "source_e7a_dir": str(e7a), "data_root": str(data),
        "counts": {"pairs": 8, "algorithms": 3, "total_runs": 24},
        "e7a_validation_ranking": [{"calibration_size": x[3], "weight_granularity": x[4],
            "pass_count": -x[0], "mean_validation_accuracy_loss_pp": x[1],
            "mean_optimized_kernel_coverage": -x[2]} for x in ranking],
        "execution": {"workers": 1, "worker_cap_gib": args.max_worker_memory_gb,
            "system_reserve_gib": args.min_free_memory_gb,
            "minimum_free_memory_before_start_gib": args.max_worker_memory_gb + args.min_free_memory_gb,
            "process_priority": "below normal", "cpu_threads": 1,
            "reason": "Sequential Windows Job Object workers; same 4 GiB cap and 5 GiB free-RAM reserve validated in E4/E7a."}}
    path = root / "protocol.json"
    if path.is_file():
        old = _read_json(path)
        if old.get("signature") != protocol["signature"]:
            raise RuntimeError("Existing E7b protocol differs; preserving existing outputs.")
        return old
    if any(root.glob("runs/*/result.json")):
        raise RuntimeError("E7b result files exist without a registered protocol.")
    _atomic_json(path, protocol)
    _atomic_json(root / "state.json", {"status": "prepared", "training_started": False,
        "planned_runs": 24, "completed_runs": 0, "updated_at": now()})
    (root / "README.md").write_text(
        "# E7b PTQ calibration algorithm comparison\n\nProtocol prepared; no conversions started. See `protocol.json`.\n", encoding="utf-8")
    return protocol


def _resilient_json_writer(original):
    def write(path, payload):
        path = Path(path)
        last = None
        for attempt in range(6):
            try:
                return original(path, payload)
            except PermissionError as error:
                last = error
                time.sleep(0.1 * (attempt + 1))
        if path.name == "state.json":
            # State display is advisory; don't lose committed evaluation progress
            # because an editor briefly holds the replace target open on Windows.
            return None
        raise last
    return write


def worker_run(args, protocol, spec):
    import gc
    import torch
    from torchvision import datasets
    from . import e4_ptq, e3_pilot
    from .baseline_data import stratified_split
    from .onnx_utils import run_ptq, qdq_coverage, ort_quantized_kernels

    e4_ptq._atomic_json = _resilient_json_writer(e4_ptq._atomic_json)
    e3_pilot._atomic_json = _resilient_json_writer(e3_pilot._atomic_json)
    e4_ptq.set_phase = e4_ptq.set_phase  # Keep module binding explicit for review.
    root = Path(args.out_dir); directory = root / "runs" / spec["run_id"]
    directory.mkdir(parents=True, exist_ok=True)
    signature = digest({"protocol": protocol["signature"], "run": spec["run_id"]})
    set_phase(directory, "verify_inputs")
    verify_files(protocol["inputs"] + protocol["data_files"] +
        [spec["checkpoint"], spec["e2_summary"], spec["fp32_source"]])
    summary = _read_json(spec["e2_summary"]["path"])
    dataset_type = datasets.CIFAR10 if spec["dataset"] == "cifar10" else datasets.CIFAR100
    classes = NUM_CLASSES[spec["dataset"]]
    base = dataset_type(protocol["data_root"], train=True, download=False)
    train_indices, val_indices = stratified_split(base.targets, classes, 5000 // classes, 42)
    data_manifest = _read_json(Path(protocol["source_e3_dir"]) / "audits/data_manifest.json")
    if index_hash(train_indices) != data_manifest["datasets"][spec["dataset"]]["training_indices_sha256"]:
        raise RuntimeError("E7b training partition differs from E2/E3.")
    subset_payload = _read_json(Path(protocol["source_e7a_dir"]) / "audits/calibration_subsets.json")
    subset = subset_payload["subsets"][spec["subset_key"]]
    indices = np.asarray(subset["indices"], dtype=np.int64)
    if index_hash(indices) != spec["calibration_indices_sha256"]:
        raise RuntimeError("E7b calibration subset hash mismatch.")
    expected = _calibration_indices(base.targets, train_indices, classes, CALIBRATION_SIZE, DRAW_SEED)
    if not np.array_equal(indices, expected) or not np.isin(indices, train_indices).all():
        raise RuntimeError("E7b calibration draw is not the registered train-only subset.")
    targets = np.asarray(base.targets, dtype=np.int64)
    val_images = np.ascontiguousarray(base.data[val_indices]); val_labels = targets[val_indices]
    calib_images = np.ascontiguousarray(base.data[indices])
    del targets, base
    fp32_path = Path(spec["fp32_source"]["path"])
    ptq_path = directory / "int8_ptq.onnx"
    conversion_path = directory / "conversion.json"
    cfg = protocol["config"]
    if conversion_path.is_file():
        conversion = _read_json(conversion_path)
        if conversion.get("signature") != signature:
            raise RuntimeError("Saved E7b conversion belongs to different protocol inputs.")
        verify_files(conversion["files"])
    else:
        timings = {"calibration_time_sec": 0., "calibration_passes": 0}
        def batches():
            started = time.perf_counter()
            yield from _prep_batches(calib_images, batch_size=cfg["calibration_batch_size"])
            timings["calibration_time_sec"] += time.perf_counter() - started
            timings["calibration_passes"] += 1
        set_phase(directory, "calibrate_and_quantize", calibration_method=spec["calibration_method"])
        started = time.perf_counter()
        notes = run_ptq(str(fp32_path), str(ptq_path), batches, per_channel=True,
            reduce_range=cfg["reduce_range"], act_type=cfg["activation_type"],
            tmp_dir=str(directory), calibrate_method=spec["calibration_method"])
        conversion_time = time.perf_counter() - started
        quantized, fp32 = ort_quantized_kernels(str(ptq_path), str(directory), low_memory=True)
        total, qdq_quantized = qdq_coverage(str(ptq_path))
        conversion = {"signature": signature, "fp32_path": str(fp32_path),
            "files": [file_record(fp32_path), file_record(ptq_path)],
            "calibration_method": spec["calibration_method"], "calibration_size": CALIBRATION_SIZE,
            "draw_seed": DRAW_SEED, "calibration_indices_sha256": spec["calibration_indices_sha256"],
            "weight_granularity": GRANULARITY, "calibration_time_sec": timings["calibration_time_sec"],
            "calibration_passes": timings["calibration_passes"], "ptq_conversion_time_sec": conversion_time,
            "ort_quantized_kernels": quantized, "ort_fp32_kernels": fp32,
            "ort_quantized_kernel_coverage": quantized / (quantized + fp32) if quantized + fp32 else None,
            "qdq_nodes": total, "qdq_quantized_nodes": qdq_quantized,
            "qdq_coverage": qdq_quantized / total if total else None,
            "fp32_onnx_bytes": fp32_path.stat().st_size, "ptq_onnx_bytes": ptq_path.stat().st_size,
            "notes": notes}
        _atomic_json(conversion_path, conversion)
        for filename in ("_preprocessed.onnx", "_ort_optimized.onnx"):
            safe_unlink(directory / filename, directory)
    del calib_images
    # The E4 split evaluator is reused. Its run-state writes are retried if
    # Windows temporarily denies replacing a file opened by a monitor/editor.
    validation = evaluate_split(directory, "validation", val_images, val_labels, val_indices,
        fp32_path, ptq_path, {"batch_size": cfg["batch_size"]}, signature)
    loss = max(0., 100 * (summary["best_val_accuracy"] - validation["ptq_accuracy"]))
    gate_cfg = {"max_validation_loss_pp": cfg["validation_thresholds"]["max_accuracy_loss_pp"],
        "min_quantized_kernel_coverage": cfg["validation_thresholds"]["min_ort_quantized_kernel_coverage"]}
    status = validation_status(validation["ptq_accuracy"], summary["best_val_accuracy"],
                               conversion["ort_quantized_kernel_coverage"], gate_cfg)
    del val_images, val_labels; gc.collect()
    set_phase(directory, "load_final_test", validation_status=status)
    test_base = dataset_type(protocol["data_root"], train=False, download=False)
    if len(test_base) != 10000:
        raise RuntimeError("Expected the full 10,000-example official test set.")
    test_labels = np.asarray(test_base.targets, dtype=np.int64)
    test = evaluate_split(directory, "test", test_base.data, test_labels, np.arange(10000),
        fp32_path, ptq_path, {"batch_size": cfg["batch_size"]}, signature)
    result = {"experiment": "E7b", **{k: spec[k] for k in (
        "run_id", "pair_id", "dataset", "architecture", "seed", "calibration_method",
        "calibration_size", "draw_seed", "weight_granularity")},
        "signature": signature, "status": status, "completed_at": now(),
        "checkpoint": spec["checkpoint"], "fp32_source": spec["fp32_source"],
        "calibration_indices_sha256": spec["calibration_indices_sha256"], "config": cfg,
        "conversion": conversion, "validation": validation, "test": test,
        "e2_validation_accuracy": summary["best_val_accuracy"], "e2_test_accuracy": summary["test_accuracy"],
        "validation_accuracy_loss_pp": loss,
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
    if not path.is_file(): return None
    result = _read_json(path)
    if result.get("content_sha256") != digest({k:v for k,v in result.items() if k != "content_sha256"}):
        raise RuntimeError(f"E7b result checksum mismatch: {path}")
    if result.get("signature") != digest({"protocol": protocol["signature"], "run": spec["run_id"]}):
        raise RuntimeError(f"E7b result protocol mismatch: {path}")
    if result.get("status") not in (*SUCCESS, "FAIL"):
        raise RuntimeError(f"E7b invalid result status: {path}")
    if verify and result["status"] in SUCCESS: verify_files(result["outputs"])
    return result


def reports(root, protocol):
    results = [read_result(root, s, protocol, verify=False) for s in protocol["runs"]]
    results = [r for r in results if r is not None]
    fields = ("run_id", "pair_id", "dataset", "architecture", "seed", "calibration_method",
        "calibration_size", "draw_seed", "weight_granularity", "status", "validation_accuracy",
        "validation_macro_f1", "validation_accuracy_loss_pp", "fp32_test_accuracy", "e2_test_accuracy",
        "test_accuracy", "test_macro_f1", "test_accuracy_delta_vs_e2_pp",
        "paired_ort_test_accuracy_delta_pp", "ort_quantized_kernel_coverage", "qdq_coverage",
        "calibration_time_sec", "ptq_conversion_time_sec", "artifact_bytes", "artifact_path", "error")
    records = root / "records"; records.mkdir(parents=True, exist_ok=True)
    temp = records / "e7b_summary.csv.tmp"
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for r in results:
            c,v,t=r.get("conversion",{}),r.get("validation",{}),r.get("test",{})
            row={k:r.get(k) for k in fields}
            row.update(validation_accuracy=v.get("ptq_accuracy"),validation_macro_f1=v.get("ptq_macro_f1"),
                fp32_test_accuracy=t.get("fp32_accuracy"),test_accuracy=t.get("ptq_accuracy"),
                test_macro_f1=t.get("ptq_macro_f1"),ort_quantized_kernel_coverage=c.get("ort_quantized_kernel_coverage"),
                qdq_coverage=c.get("qdq_coverage"),calibration_time_sec=c.get("calibration_time_sec"),
                ptq_conversion_time_sec=c.get("ptq_conversion_time_sec"),artifact_bytes=c.get("ptq_onnx_bytes"),
                artifact_path=c.get("files",[{},{}])[-1].get("path"),error=r.get("error"))
            writer.writerow(row)
    os.replace(temp, records / "e7b_summary.csv")
    counts={s:sum(r["status"]==s for r in results) for s in (*SUCCESS,"FAIL")}
    lines=["# E7b PTQ calibration algorithm comparison","",
        f"Completed conditions: {len(results)}/24. Outcomes: {counts}.","",
        "All conditions use 128 training examples, per-channel S8 weights, U8 activations, reduce_range=True, and the same seed-2218 training-only subset for each dataset. Only MinMax, Entropy, or Percentile calibration varies.","",
        "Validation metrics determine support labels and algorithm comparisons. Test results are report-only.","",
        "| Method | Completed | PASS | DEGRADED | FAIL | Mean validation accuracy loss (pp) | Mean test accuracy (report-only) |","|---|---:|---:|---:|---:|---:|---:|"]
    for method in CALIBRATION_METHODS:
        group=[r for r in results if r["calibration_method"]==method]
        measured=[r for r in group if "validation_accuracy_loss_pp" in r and "test" in r]
        ml=np.mean([r["validation_accuracy_loss_pp"] for r in measured]) if measured else float("nan")
        mt=100*np.mean([r["test"]["ptq_accuracy"] for r in measured]) if measured else float("nan")
        lines.append(f"| {method} | {len(group)} | {sum(r['status']=='PASS' for r in group)} | {sum(r['status']=='DEGRADED' for r in group)} | {sum(r['status']=='FAIL' for r in group)} | {ml:.3f} | {mt:.2f}% |")
    lines += ["","Detailed run-level metrics: `records/e7b_summary.csv`. Paired predictions and conversion artifacts are under `runs/`.",""]
    (root/"summary.md").write_text("\n".join(lines),encoding="utf-8")
    return counts


def controller_state(root,protocol,status,**details):
    counts=reports(root,protocol)
    _atomic_json(root/"state.json",{"status":status,"updated_at":now(),"controller_pid":os.getpid(),
        "planned_runs":24,"completed_runs":sum(counts.values()),"counts":counts,**details})


@contextlib.contextmanager
def controller_lock(root):
    import msvcrt
    with (root/"controller.lock").open("a+b") as f:
        if f.tell()==0: f.write(b"0"); f.flush()
        f.seek(0)
        try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError as error: raise RuntimeError("An E7b controller already owns this output directory.") from error
        try: yield
        finally: f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def controller(args,protocol):
    if os.name!="nt": raise OSError("E7b requires Windows Job Objects for worker memory limits.")
    _set_below_normal_priority(); root=Path(args.out_dir)
    with controller_lock(root):
        mp=root/"completion_manifest.json"
        if mp.is_file():
            m=_read_json(mp)
            if m.get("signature")!=protocol["signature"]: raise RuntimeError("E7b manifest protocol mismatch.")
            verify_files(m["files"]); print("E7b is complete; frozen outputs verified.",flush=True); return
        controller_state(root,protocol,"running",active_run_id=None)
        for spec in protocol["runs"]:
            previous=read_result(root,spec,protocol)
            if previous and (previous["status"]!="FAIL" or not args.retry_failed): continue
            cap=int(args.max_worker_memory_gb*GIB); reserve=int(args.min_free_memory_gb*GIB)
            free=_available_physical_memory_bytes()
            while free < cap+reserve:
                controller_state(root,protocol,"waiting_for_memory",active_run_id=spec["run_id"],
                    available_memory_bytes=free,required_memory_bytes=cap+reserve)
                print(f"[WAIT MEMORY] {spec['run_id']}: RAM {free/GIB:.2f}/{(cap+reserve)/GIB:.2f} GiB",flush=True)
                time.sleep(10); free=_available_physical_memory_bytes()
            d=root/"runs"/spec["run_id"]; d.mkdir(parents=True,exist_ok=True)
            if previous:
                h=d/"history"; h.mkdir(exist_ok=True)
                (d/"result.json").replace(h/f"result_{time.time_ns()}.json")
            name=f"Local\\QuantbenchE7b-{uuid.uuid4().hex}"
            command=[sys.executable,str(Path(__file__).resolve().parents[2]/"e7b_main_ptq.py"),
                "--out-dir",str(root),"--worker-run-id",spec["run_id"],"--worker-job-name",name,
                "--max-worker-memory-gb",str(args.max_worker_memory_gb),
                "--min-free-memory-gb",str(args.min_free_memory_gb)]
            env=os.environ.copy(); tmp=str(root/"runtime_tmp"); Path(tmp).mkdir(parents=True,exist_ok=True)
            env["TEMP"]=tmp; env["TMP"]=tmp
            stopped=False
            with (d/"worker.log").open("a",encoding="utf-8") as log:
                log.write(f"\nE7b attempt started {now()}\n"); log.flush()
                with _WindowsMemoryLimitedJob(cap,name) as job:
                    proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,
                        creationflags=_WindowsMemoryLimitedJob.CREATE_SUSPENDED|0x00004000)
                    job.assign_and_resume(proc); last=None
                    while True:
                        try: code=proc.wait(timeout=5); break
                        except subprocess.TimeoutExpired:
                            if _available_physical_memory_bytes()<reserve:
                                stopped=True; job.terminate(); code=proc.wait(); break
                            try: phase=_read_json(d/"state.json")
                            except (OSError,json.JSONDecodeError): phase={}
                            controller_state(root,protocol,"running",active_run_id=spec["run_id"],worker_pid=proc.pid,
                                worker_cap_bytes=cap,system_reserve_bytes=reserve,progress=phase)
                            if phase.get("phase")!=last:
                                print(f"[PHASE] {spec['run_id']} {phase.get('phase')}",flush=True); last=phase.get("phase")
                    peak=job.peak_process_memory_bytes()
            usage={"process_id":proc.pid,"exit_code":code,"peak_process_memory_bytes":peak,
                "worker_cap_bytes":cap,"system_reserve_bytes":reserve,"completed_at":now()}
            _atomic_json(d/"resource_usage.json",usage)
            if stopped:
                controller_state(root,protocol,"paused_memory_reserve",active_run_id=None,
                    interrupted_run_id=spec["run_id"],resource_usage=usage); return
            result=read_result(root,spec,protocol)
            if result is None:
                tail=(d/"worker.log").read_text(encoding="utf-8",errors="replace")[-1600:]
                result={"experiment":"E7b",**{k:spec[k] for k in ("run_id","pair_id","dataset","architecture","seed","calibration_method","calibration_size","draw_seed","weight_granularity")},
                    "signature":digest({"protocol":protocol["signature"],"run":spec["run_id"]}),"status":"FAIL",
                    "completed_at":now(),"error":f"Worker exit {code} without result. {tail}"}
                write_result(d,result)
            attempts=root/"records/attempts.jsonl"; attempts.parent.mkdir(parents=True,exist_ok=True)
            with attempts.open("a",encoding="utf-8") as f: f.write(json.dumps({"run_id":spec["run_id"],"outcome":result["status"],**usage})+"\n")
            print(f"[WORKER EXIT] {spec['run_id']} {result['status']}; peak={peak/GIB:.2f} GiB",flush=True)
        counts=reports(root,protocol); status="complete_with_failures" if counts["FAIL"] else "complete"
        files=[root/"protocol.json",root/"records/e7b_summary.csv",root/"summary.md"]
        for spec in protocol["runs"]:
            result=read_result(root,spec,protocol)
            if result is None: raise RuntimeError(f"Missing E7b result: {spec['run_id']}")
            files.append(root/"runs"/spec["run_id"] / "result.json")
            files.extend(Path(x["path"]) for x in result.get("outputs",[]))
            usage=root/"runs"/spec["run_id"]/"resource_usage.json"
            if usage.is_file(): files.append(usage)
        _atomic_json(mp,{"experiment":"E7b","status":status,"completed_at":now(),
            "signature":protocol["signature"],"files":[file_record(p) for p in sorted(set(files),key=str)]})
        controller_state(root,protocol,status,active_run_id=None)
        print(f"E7b finished: {counts}",flush=True)


def build_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root",default="data"); p.add_argument("--e2-dir",default="results/e2")
    p.add_argument("--e3-dir",default="results/e3"); p.add_argument("--e7a-dir",default="results/e7a")
    p.add_argument("--out-dir",default="results/e7b")
    p.add_argument("--max-worker-memory-gb",type=float,default=4.)
    p.add_argument("--min-free-memory-gb",type=float,default=5.)
    p.add_argument("--prepare-only",action="store_true"); p.add_argument("--status",action="store_true")
    p.add_argument("--retry-failed",action="store_true")
    p.add_argument("--worker-run-id",help=argparse.SUPPRESS); p.add_argument("--worker-job-name",help=argparse.SUPPRESS)
    return p


def main():
    args=build_parser().parse_args(); root=Path(args.out_dir)
    if args.status:
        print(json.dumps(_read_json(root/"state.json") if (root/"state.json").is_file()
            else {"status":"prepared" if (root/"protocol.json").is_file() else "not_started"},indent=2)); return
    if min(args.max_worker_memory_gb,args.min_free_memory_gb)<=0:
        raise ValueError("Worker memory cap and free-RAM reserve must be positive.")
    if args.worker_run_id:
        protocol=_read_json(root/"protocol.json")
        spec=next((s for s in protocol["runs"] if s["run_id"]==args.worker_run_id),None)
        if spec is None: raise ValueError("Worker run ID is not registered in the E7b protocol.")
        _verify_worker_job(args.worker_job_name,int(args.max_worker_memory_gb*GIB))
        if _available_physical_memory_bytes()<args.min_free_memory_gb*GIB:
            raise MemoryError("E7b worker started below its system-memory reserve.")
        _set_below_normal_priority()
        import torch
        torch.set_num_threads(1); torch.set_num_interop_threads(1)
        d=root/"runs"/spec["run_id"]
        try: worker_run(args,protocol,spec)
        except Exception as error:
            traceback.print_exc()
            result={"experiment":"E7b",**{k:spec[k] for k in ("run_id","pair_id","dataset","architecture","seed","calibration_method","calibration_size","draw_seed","weight_granularity")},
                "signature":digest({"protocol":protocol["signature"],"run":spec["run_id"]}),
                "status":"FAIL","completed_at":now(),"error":f"{type(error).__name__}: {str(error)[:700]}"}
            write_result(d,result); raise
        return
    protocol=prepare_protocol(args)
    if args.prepare_only:
        print(f"E7b protocol prepared: 24 runs; no PTQ conversions started.",flush=True); return
    controller(args,protocol)


if __name__=="__main__": main()
