"""Run the bounded E3 validation-only PTQ and QAT settings pilot."""
import argparse
import ctypes
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .e3_paths import e3_result_path

import numpy as np

from .data import DATASET_NAMES, NUM_CLASSES, prep_np
from .evaluation import agreement, top1, torch_logits
from .models import MODEL_NAMES, build_model, make_qat_model
from .onnx_utils import (
    export_onnx,
    ort_logits,
    ort_quantized_kernels,
    qdq_coverage,
    run_ptq,
)
from .training import train_epoch

SEED = 42
RESOLUTION = 224
GIB = 1024 ** 3
DEFAULT_WORKER_MEMORY_GB = 5.0
DEFAULT_FREE_MEMORY_RESERVE_GB = 5.0
VALIDATION_EXAMPLES = 1000
CALIBRATION_SIZES = (128, 512, 2048)
CALIBRATION_METHODS = ("MinMax", "Entropy", "Percentile")
RUNTIME_SETTINGS = (
    ("u8", False),
    ("s8", False),
    ("u8", True),
    ("s8", True),
)
QAT_PAIRS = (("resnet18", "cifar10"), ("efficientnet_b0", "cifar100"))
QAT_LEARNING_RATES = (0.001, 0.0001)
QAT_BATCH_SIZE = 16
CSV_FIELDS = (
    "run_id", "stage", "dataset", "architecture", "seed",
    "calibration_method", "calibration_size", "weight_granularity",
    "activation_type", "reduce_range", "qat_learning_rate", "qat_epochs",
    "qat_batch_size",
    "status", "fp32_validation_accuracy", "validation_accuracy",
    "accuracy_delta_pp", "accuracy_loss_pp", "qdq_conv_gemm_coverage",
    "ort_quantized_kernels", "ort_fp32_kernels",
    "ort_quantized_kernel_coverage", "conversion_or_training_time_sec",
    "runtime_key", "worker_process_id", "checkpoint_path",
    "artifact_path", "worker_memory_limit_bytes",
    "worker_peak_memory_bytes",
    "note",
)
NUMERIC_FIELDS = {
    "seed", "calibration_size", "qat_epochs", "qat_batch_size",
    "fp32_validation_accuracy",
    "validation_accuracy", "accuracy_delta_pp", "accuracy_loss_pp",
    "qdq_conv_gemm_coverage", "ort_quantized_kernels", "ort_fp32_kernels",
    "ort_quantized_kernel_coverage", "conversion_or_training_time_sec",
    "qat_learning_rate", "worker_memory_limit_bytes",
    "worker_peak_memory_bytes",
}


def _check_memory_headroom(available_bytes, worker_limit_bytes,
                           free_reserve_bytes):
    required = worker_limit_bytes + free_reserve_bytes
    if available_bytes < required:
        raise MemoryError(
            "E3 candidate not started: available physical memory is "
            f"{available_bytes / GIB:.2f} GiB; at least "
            f"{required / GIB:.2f} GiB is required "
            f"({worker_limit_bytes / GIB:.2f} GiB worker limit + "
            f"{free_reserve_bytes / GIB:.2f} GiB system reserve)."
        )


def _worker_environment():
    environment = os.environ.copy()
    allocator_config = environment.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments" not in allocator_config:
        allocator_config = (
            f"{allocator_config}," if allocator_config else ""
        ) + "expandable_segments:True"
    environment["PYTORCH_CUDA_ALLOC_CONF"] = allocator_config
    return environment


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _available_physical_memory_bytes():
    if os.name != "nt":
        raise OSError(
            "E3 physical-memory enforcement currently requires Windows."
        )
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(status)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GlobalMemoryStatusEx.argtypes = [
        ctypes.POINTER(_MemoryStatusEx)
    ]
    kernel32.GlobalMemoryStatusEx.restype = ctypes.c_int
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(status.ullAvailPhys)


class _IoCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_ulonglong),
        ("WriteOperationCount", ctypes.c_ulonglong),
        ("OtherOperationCount", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


class _JobBasicLimitInformation(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", ctypes.c_ulong),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_ulong),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_ulong),
        ("SchedulingClass", ctypes.c_ulong),
    ]


class _JobExtendedLimitInformation(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JobBasicLimitInformation),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _ThreadEntry32(ctypes.Structure):
    _fields_ = [
        ("dwSize", ctypes.c_ulong),
        ("cntUsage", ctypes.c_ulong),
        ("th32ThreadID", ctypes.c_ulong),
        ("th32OwnerProcessID", ctypes.c_ulong),
        ("tpBasePri", ctypes.c_long),
        ("tpDeltaPri", ctypes.c_long),
        ("dwFlags", ctypes.c_ulong),
    ]


class _WindowsMemoryLimitedJob:
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    CREATE_SUSPENDED = 0x00000004

    def __init__(self, process_memory_limit, name):
        if os.name != "nt":
            raise OSError("Windows Job Objects are required for E3 workers.")
        self.process_memory_limit = process_memory_limit
        self.name = name
        self.handle = None
        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel32.CreateJobObjectW.argtypes = [
            ctypes.c_void_p, ctypes.c_wchar_p
        ]
        self.kernel32.CreateJobObjectW.restype = ctypes.c_void_p
        self.kernel32.SetInformationJobObject.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong
        ]
        self.kernel32.SetInformationJobObject.restype = ctypes.c_int
        self.kernel32.AssignProcessToJobObject.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p
        ]
        self.kernel32.AssignProcessToJobObject.restype = ctypes.c_int
        self.kernel32.TerminateJobObject.argtypes = [
            ctypes.c_void_p, ctypes.c_uint
        ]
        self.kernel32.TerminateJobObject.restype = ctypes.c_int
        self.kernel32.QueryInformationJobObject.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
        ]
        self.kernel32.QueryInformationJobObject.restype = ctypes.c_int
        self.kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        self.kernel32.CloseHandle.restype = ctypes.c_int
        self.kernel32.CreateToolhelp32Snapshot.argtypes = [
            ctypes.c_ulong, ctypes.c_ulong
        ]
        self.kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
        self.kernel32.Thread32First.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_ThreadEntry32)
        ]
        self.kernel32.Thread32First.restype = ctypes.c_int
        self.kernel32.Thread32Next.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(_ThreadEntry32)
        ]
        self.kernel32.Thread32Next.restype = ctypes.c_int
        self.kernel32.OpenThread.argtypes = [
            ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong
        ]
        self.kernel32.OpenThread.restype = ctypes.c_void_p
        self.kernel32.ResumeThread.argtypes = [ctypes.c_void_p]
        self.kernel32.ResumeThread.restype = ctypes.c_ulong

    def __enter__(self):
        self.handle = self.kernel32.CreateJobObjectW(None, self.name)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = _JobExtendedLimitInformation()
        limits.BasicLimitInformation.LimitFlags = (
            self.JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | self.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        limits.ProcessMemoryLimit = self.process_memory_limit
        if not self.kernel32.SetInformationJobObject(
            self.handle,
            self.JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(limits),
            ctypes.sizeof(limits),
        ):
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise error
        return self

    def assign_and_resume(self, process):
        if not self.kernel32.AssignProcessToJobObject(
            self.handle, ctypes.c_void_p(int(process._handle))
        ):
            error = ctypes.WinError(ctypes.get_last_error())
            process.kill()
            process.wait()
            raise error
        try:
            self._resume_process(process.pid)
        except BaseException:
            self.terminate()
            process.wait()
            raise

    def _resume_process(self, process_id):
        snapshot = self.kernel32.CreateToolhelp32Snapshot(0x00000004, 0)
        invalid_handle = ctypes.c_void_p(-1).value
        if not snapshot or snapshot == invalid_handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            entry = _ThreadEntry32()
            entry.dwSize = ctypes.sizeof(entry)
            found = self.kernel32.Thread32First(
                snapshot, ctypes.byref(entry)
            )
            while found:
                if entry.th32OwnerProcessID == process_id:
                    thread = self.kernel32.OpenThread(
                        0x0002, False, entry.th32ThreadID
                    )
                    if not thread:
                        raise ctypes.WinError(ctypes.get_last_error())
                    try:
                        if self.kernel32.ResumeThread(thread) == 0xFFFFFFFF:
                            raise ctypes.WinError(ctypes.get_last_error())
                    finally:
                        self.kernel32.CloseHandle(thread)
                    return
                found = self.kernel32.Thread32Next(
                    snapshot, ctypes.byref(entry)
                )
            raise RuntimeError(
                f"Could not find the suspended E3 worker thread for PID "
                f"{process_id}."
            )
        finally:
            self.kernel32.CloseHandle(snapshot)

    def terminate(self, exit_code=1):
        if self.handle and not self.kernel32.TerminateJobObject(
            self.handle, exit_code
        ):
            raise ctypes.WinError(ctypes.get_last_error())

    def peak_process_memory_bytes(self):
        limits = _JobExtendedLimitInformation()
        returned = ctypes.c_ulong()
        if not self.kernel32.QueryInformationJobObject(
            self.handle,
            self.JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(limits),
            ctypes.sizeof(limits),
            ctypes.byref(returned),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(limits.PeakProcessMemoryUsed)

    def close(self):
        if self.handle:
            if not self.kernel32.CloseHandle(self.handle):
                raise ctypes.WinError(ctypes.get_last_error())
            self.handle = None

    def __exit__(self, _exc_type, _exc_value, _traceback):
        self.close()


def _verify_worker_job(name, expected_process_memory_limit):
    if os.name != "nt" or not name:
        raise RuntimeError(
            "E3 worker mode requires a controller-created Windows memory job."
        )
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenJobObjectW.argtypes = [
        ctypes.c_ulong, ctypes.c_int, ctypes.c_wchar_p
    ]
    kernel32.OpenJobObjectW.restype = ctypes.c_void_p
    kernel32.IsProcessInJob.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)
    ]
    kernel32.IsProcessInJob.restype = ctypes.c_int
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.QueryInformationJobObject.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),
    ]
    kernel32.QueryInformationJobObject.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    handle = kernel32.OpenJobObjectW(0x0004, False, name)
    if not handle:
        raise RuntimeError(
            "E3 worker has no controller-created memory-limited job."
        ) from ctypes.WinError(ctypes.get_last_error())
    try:
        is_member = ctypes.c_int()
        if not kernel32.IsProcessInJob(
            kernel32.GetCurrentProcess(), handle, ctypes.byref(is_member)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        if not is_member.value:
            raise RuntimeError(
                "E3 worker is not assigned to its controller memory job."
            )
        limits = _JobExtendedLimitInformation()
        returned = ctypes.c_ulong()
        if not kernel32.QueryInformationJobObject(
            handle,
            _WindowsMemoryLimitedJob.JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(limits),
            ctypes.sizeof(limits),
            ctypes.byref(returned),
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        required_flags = (
            _WindowsMemoryLimitedJob.JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | _WindowsMemoryLimitedJob.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        if (
            limits.ProcessMemoryLimit != expected_process_memory_limit
            or (
                limits.BasicLimitInformation.LimitFlags & required_flags
            ) != required_flags
        ):
            raise RuntimeError(
                "E3 worker memory job does not match the requested process "
                "limit and kill-on-close safeguards."
            )
    finally:
        kernel32.CloseHandle(handle)


def _read_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def _atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")
    os.replace(temporary, path)


def _stratified_validation_indices(labels, indices, num_classes, count, seed):
    per_class = count // num_classes
    remainder = count % num_classes
    rng = np.random.default_rng(seed)
    selected = []
    labels = np.asarray(labels)
    for label in range(num_classes):
        class_indices = np.asarray(indices)[labels[np.asarray(indices)] == label]
        take = per_class + int(label < remainder)
        if len(class_indices) < take:
            raise ValueError(
                f"Validation class {label} has {len(class_indices)} examples; "
                f"{take} required."
            )
        selected.extend(
            rng.choice(class_indices, size=take, replace=False).tolist()
        )
    return np.asarray(selected, dtype=np.int64)


def _calibration_indices(labels, train_indices, num_classes, count, seed):
    per_class = count // num_classes
    remainder = count % num_classes
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    selected = []
    train_indices = np.asarray(train_indices)
    for label in range(num_classes):
        class_indices = train_indices[labels[train_indices] == label]
        take = per_class + int(label < remainder)
        if len(class_indices) < take:
            raise ValueError(
                f"Training class {label} has {len(class_indices)} examples; "
                f"{take} required for calibration."
            )
        selected.extend(rng.choice(class_indices, size=take, replace=False).tolist())
    return np.asarray(selected, dtype=np.int64)


def _prep_batches(images, resolution=RESOLUTION, batch_size=32):
    for start in range(0, len(images), batch_size):
        yield prep_np(
            np.ascontiguousarray(
                images[start:start + batch_size].transpose(0, 3, 1, 2)
            ),
            resolution,
        )


def _torch_logits(model, images, device, batch_size=32):
    channels_first = np.ascontiguousarray(images.transpose(0, 3, 1, 2))
    return torch_logits(
        model, channels_first, RESOLUTION, device, batch_size=batch_size
    )


def _move_qat_model_to_device(model, device):
    return model.to(device)


def _validation_metrics(onnx_path, val_images, val_labels, fp32_accuracy,
                        batch_size=4):
    logits = ort_logits(
        onnx_path, _prep_batches(val_images, batch_size=batch_size),
        low_memory=True,
    )
    accuracy = top1(logits, val_labels)
    delta_pp = (accuracy - fp32_accuracy) * 100
    return {
        "validation_accuracy": accuracy,
        "accuracy_delta_pp": delta_pp,
        "accuracy_loss_pp": max(0.0, -delta_pp),
        "logits": logits,
    }


def _gate_result(row, accuracy_threshold, kernel_threshold):
    accuracy_loss = _finite_float(row.get("accuracy_loss_pp"))
    kernel_coverage = _finite_float(
        row.get("ort_quantized_kernel_coverage")
    )
    return (
        row.get("status") != "FAIL"
        and accuracy_loss is not None
        and kernel_coverage is not None
        and accuracy_loss <= accuracy_threshold + 1e-9
        and kernel_coverage + 1e-12 >= kernel_threshold
    )


def _finite_float(value):
    if value in (None, ""):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if np.isfinite(numeric) else None


def select_common_candidate(rows, candidate_field, candidates,
                            accuracy_threshold, kernel_threshold,
                            *, tie_breaker="coverage"):
    """Rank candidates by gate passes, mean validation loss, then coverage."""
    if tie_breaker not in ("coverage", "time"):
        raise ValueError("tie_breaker must be 'coverage' or 'time'.")
    candidates = list(candidates)
    if not candidates:
        raise ValueError("At least one pilot candidate is required.")
    rankings = []
    for candidate in candidates:
        group = [row for row in rows if row.get(candidate_field) == candidate]
        if not group:
            continue
        passing = sum(
            _gate_result(row, accuracy_threshold, kernel_threshold)
            for row in group
        )
        usable_rows = [
            row for row in group
            if row.get("status") != "FAIL"
            and (
                _finite_float(row.get("accuracy_loss_pp")) is not None
                or _finite_float(
                    row.get("ort_quantized_kernel_coverage")
                ) is not None
            )
        ]
        losses = [
            loss for row in usable_rows
            if (loss := _finite_float(row.get("accuracy_loss_pp"))) is not None
        ]
        coverages = [
            coverage for row in usable_rows
            if (coverage := _finite_float(
                row.get("ort_quantized_kernel_coverage")
            )) is not None
        ]
        if not usable_rows:
            mean_loss = float("inf")
            mean_coverage = -1.0
        else:
            mean_loss = float(np.mean(losses)) if losses else float("inf")
            mean_coverage = (
                float(np.mean(coverages)) if coverages else -1.0
            )
        rankings.append({
            "candidate": candidate,
            "pairs_evaluated": len(group),
            "pairs_with_metrics": len(usable_rows),
            "pairs_failed": sum(
                row.get("status") == "FAIL" for row in group
            ),
            "pairs_passing_both_gates": passing,
            "mean_accuracy_loss_pp": mean_loss,
            "mean_quantized_kernel_coverage": mean_coverage,
        })
        if tie_breaker == "time":
            times = [
                elapsed for row in usable_rows
                if (elapsed := _finite_float(
                    row.get("conversion_or_training_time_sec")
                )) is not None
            ]
            rankings[-1]["mean_candidate_time_sec"] = (
                float(np.mean(times)) if times else float("inf")
            )
    if not rankings:
        raise RuntimeError(
            f"No results available to select {candidate_field}."
        )
    if all(ranking["pairs_with_metrics"] == 0 for ranking in rankings):
        raise RuntimeError(
            f"No {candidate_field} candidates produced measurable results; "
            "selection cannot proceed until failed candidates are resolved."
        )
    rankings.sort(key=lambda result: (
        -result["pairs_passing_both_gates"],
        result["mean_accuracy_loss_pp"],
        result["mean_candidate_time_sec"] if tie_breaker == "time"
        else -result["mean_quantized_kernel_coverage"],
        str(result["candidate"]),
    ))
    return rankings[0]["candidate"], rankings


class PilotRunner:
    def __init__(self, args):
        self.args = args
        self.root = Path(args.out_dir)
        self.artifacts = self.root / "artifacts"
        self.root.mkdir(parents=True, exist_ok=True)
        self.artifacts.mkdir(parents=True, exist_ok=True)
        self.results_path = e3_result_path(self.root, "pilot_results.csv")
        self.state_path = self.root / "pilot_state.json"
        self.protocol_path = Path(args.protocol)
        if not self.protocol_path.is_file() and self.protocol_path.name == "pilot_protocol.json":
            self.protocol_path = e3_result_path(self.protocol_path.parent, "pilot_protocol.json")
        self.protocol = _read_json(self.protocol_path)
        self.rows = self._load_rows()
        self.device = None
        self.dataset_cache = {}

    def _load_rows(self):
        if not self.results_path.is_file():
            return []
        with self.results_path.open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
            for row in rows:
                for key in NUMERIC_FIELDS:
                    value = row.get(key)
                    row[key] = _finite_float(value)
                for key in ("seed", "calibration_size", "qat_epochs",
                            "qat_batch_size", "ort_quantized_kernels",
                            "ort_fp32_kernels"):
                    if isinstance(row.get(key), float) and row[key].is_integer():
                        row[key] = int(row[key])
                value = row.get("reduce_range")
                if value not in (None, ""):
                    row["reduce_range"] = value.lower() == "true"
        return rows

    def _save_row(self, row):
        row.setdefault(
            "runtime_key",
            f"{row.get('activation_type')}-rr{int(bool(row.get('reduce_range')))}"
            if row.get("activation_type") else "",
        )
        rows_by_id = {existing["run_id"]: existing for existing in self.rows}
        rows_by_id[row["run_id"]] = row
        temporary = self.results_path.with_suffix(
            self.results_path.suffix + ".tmp"
        )
        with temporary.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for existing in rows_by_id.values():
                writer.writerow({
                    key: json.dumps(value)
                    if isinstance(value, (dict, list, tuple)) else value
                    for key, value in existing.items()
                })
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, self.results_path)
        self.rows = list(rows_by_id.values())
        _atomic_json(self.state_path, {
            "status": "running",
            "completed_rows": len(self.rows),
            "expected_maximum_rows": 76,
            "active_run_id": None,
            "last_run_id": row["run_id"],
            "last_run_status": row["status"],
        })

    def _set_active_run(self, run_id):
        _atomic_json(self.state_path, {
            "status": "running",
            "completed_rows": len(self.rows),
            "expected_maximum_rows": 76,
            "active_run_id": run_id,
            "active_run_started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

    def _set_paused(self, run_id, note, **details):
        state = {
            "status": "paused",
            "completed_rows": len(self.rows),
            "expected_maximum_rows": 76,
            "active_run_id": None,
            "interrupted_run_id": run_id,
            "pause_note": note,
        }
        state.update(details)
        _atomic_json(self.state_path, state)

    def _existing(self, run_id, artifact_path):
        for row in reversed(self.rows):
            if row.get("run_id") == run_id and row.get("status") in ("PASS", "DEGRADED"):
                return Path(artifact_path).is_file()
        return False

    def _retry_failed_stage(self, stage):
        return stage in self.args.retry_failed_stage

    @staticmethod
    def _ptq_run_id(dataset_name, model_name, method, size, act_type, reduce_range):
        return (
            f"ptq-{dataset_name}-{model_name}"
            f"-{method.lower()}-n{size}-{act_type}-rr{int(reduce_range)}"
        )

    @staticmethod
    def _qat_run_id(dataset_name, model_name, learning_rate):
        return (
            f"qat-lr{learning_rate:g}-{dataset_name}-"
            f"{model_name}-seed{SEED}-epoch1"
        )

    def _run_candidate_in_fresh_process(self, stage, model_name, dataset_name,
                                        method=None, size=None, act_type=None,
                                        reduce_range=False, learning_rate=None):
        if stage == "qat_learning_rate":
            run_id = self._qat_run_id(
                dataset_name, model_name, learning_rate
            )
            artifact = (
                self.artifacts / dataset_name / model_name / f"seed_{SEED}"
                / f"{run_id}.onnx"
            )
        else:
            run_id = self._ptq_run_id(
                dataset_name, model_name, method, size, act_type,
                reduce_range,
            )
            artifact = (
                self.artifacts / dataset_name / model_name / f"seed_{SEED}"
                / f"{run_id}.onnx"
            )
        existing = next(
            (row for row in reversed(self.rows)
             if row.get("run_id") == run_id),
            None,
        )
        if (
            existing
            and existing.get("status") == "FAIL"
            and not self._retry_failed_stage(stage)
        ):
            print(
                f"[SKIP FAILED] {run_id}; use "
                f"--retry-failed-stage {stage} to retry",
                flush=True,
            )
            return existing
        if (
            existing
            and existing.get("status") in ("PASS", "DEGRADED")
            and artifact.is_file()
        ):
            corrected_status = (
                "PASS"
                if _gate_result(
                    existing, self.args.max_accuracy_loss_pp,
                    self.args.min_quant_kernel_coverage,
                )
                else "DEGRADED"
            )
            if existing.get("status") != corrected_status:
                existing["status"] = corrected_status
                self._save_row(existing)
            print(f"[REUSE] {run_id}", flush=True)
            return existing

        if os.name != "nt":
            raise OSError(
                "E3 candidate workers require Windows Job Object memory "
                "limits; refusing to run without an enforced memory cap."
            )
        worker_limit = int(self.args.max_worker_memory_gb * GIB)
        free_reserve = int(self.args.min_free_memory_gb * GIB)
        job_name = f"Local\\QuantbenchE3-{uuid.uuid4().hex}"
        command = [
            sys.executable,
            str(Path(__file__).resolve().parents[2] / "e3_validation_pilot.py"),
            "--data-root", str(self.args.data_root),
            "--e2-dir", str(self.args.e2_dir),
            "--out-dir", str(self.args.out_dir),
            "--protocol", str(self.args.protocol),
            "--opset", str(self.args.opset),
            "--cpu-threads", str(self.args.cpu_threads),
            "--calibration-batch-size", str(self.args.calibration_batch_size),
            "--validation-batch-size", str(self.args.validation_batch_size),
            "--max-accuracy-loss-pp", str(self.args.max_accuracy_loss_pp),
            "--min-quant-kernel-coverage",
            str(self.args.min_quant_kernel_coverage),
            "--worker-run-id", run_id,
            "--worker-stage", stage,
            "--worker-model", model_name,
            "--worker-dataset", dataset_name,
            "--worker-job-name", job_name,
            "--max-worker-memory-gb",
            str(self.args.max_worker_memory_gb),
            "--min-free-memory-gb",
            str(self.args.min_free_memory_gb),
        ]
        if method is not None:
            command.extend(("--worker-method", method))
        if size is not None:
            command.extend(("--worker-size", str(size)))
        if act_type is not None:
            command.extend(("--worker-activation-type", act_type))
        if reduce_range:
            command.append("--worker-reduce-range")
        if learning_rate is not None:
            command.extend(("--worker-learning-rate", str(learning_rate)))
        if getattr(self.args, "review_qat_export", False):
            command.extend(("--review-qat-export", "--qat-source-dir",
                            str(self.args.qat_source_dir),
                            "--qat-comparison-device", self.args.qat_comparison_device))

        if os.name == "nt":
            available = _available_physical_memory_bytes()
            try:
                _check_memory_headroom(
                    available, worker_limit, free_reserve
                )
            except MemoryError as error:
                self._set_paused(
                    run_id, str(error), available_memory_bytes=available,
                    worker_memory_limit_bytes=worker_limit,
                    minimum_free_memory_bytes=free_reserve,
                )
                raise
        self._set_active_run(run_id)
        print(
            f"[WORKER START] {run_id}; one candidate in a fresh process; "
            f"memory cap={self.args.max_worker_memory_gb:g} GiB; "
            f"system free-memory reserve={self.args.min_free_memory_gb:g} GiB",
            flush=True,
        )
        peak_memory = None
        memory_stop = False
        try:
            if os.name == "nt":
                with _WindowsMemoryLimitedJob(worker_limit, job_name) as job:
                    process = subprocess.Popen(
                        command,
                        creationflags=_WindowsMemoryLimitedJob.CREATE_SUSPENDED,
                        env=_worker_environment(),
                    )
                    job.assign_and_resume(process)
                    while True:
                        try:
                            return_code = process.wait(timeout=1)
                            break
                        except subprocess.TimeoutExpired:
                            available = _available_physical_memory_bytes()
                            if available < free_reserve:
                                memory_stop = True
                                job.terminate()
                                return_code = process.wait()
                                break
                    peak_memory = job.peak_process_memory_bytes()
            else:
                completed = subprocess.run(command, check=False)
                return_code = completed.returncode
        except BaseException:
            self._set_paused(
                run_id,
                "Candidate worker was interrupted; its result must be "
                "verified before retrying.",
            )
            raise
        if memory_stop:
            self._set_paused(
                run_id,
                "Worker terminated because available system memory fell "
                "below the configured reserve.",
                worker_exit_code=return_code,
                worker_memory_limit_bytes=worker_limit,
                available_memory_bytes=available,
                minimum_free_memory_bytes=free_reserve,
                worker_peak_memory_bytes=peak_memory,
            )
            raise MemoryError(
                f"E3 worker {run_id} was stopped after free physical memory "
                f"fell below {self.args.min_free_memory_gb:g} GiB."
            )
        if return_code != 0:
            self._set_paused(
                run_id,
                "Candidate worker exited unsuccessfully; completed rows "
                "are preserved and this candidate must be retried.",
                worker_exit_code=return_code,
                worker_memory_limit_bytes=worker_limit,
                worker_peak_memory_bytes=peak_memory,
            )
            raise RuntimeError(
                f"E3 worker for {run_id} exited with code "
                f"{return_code}; completed rows remain saved."
            )
        self.rows = self._load_rows()
        result = next(
            (row for row in reversed(self.rows)
             if row.get("run_id") == run_id),
            None,
        )
        if result is None:
            raise RuntimeError(
                f"E3 worker exited successfully without recording {run_id}."
            )
        result["worker_memory_limit_bytes"] = worker_limit
        result["worker_peak_memory_bytes"] = peak_memory
        self._save_row(result)
        _atomic_json(self.state_path, {
            "status": "running",
            "completed_rows": len(self.rows),
            "expected_maximum_rows": 76,
            "active_run_id": None,
            "last_run_id": run_id,
            "last_run_status": result["status"],
            "worker_memory_limit_bytes": worker_limit,
            "worker_peak_memory_bytes": peak_memory,
        })
        print(
            f"[WORKER EXIT] {run_id}; status={result['status']}; "
            "candidate process memory released",
            flush=True,
        )
        return result

    def _dataset(self, dataset_name):
        if dataset_name in self.dataset_cache:
            return self.dataset_cache[dataset_name]

        from .baseline_data import stratified_split
        from torchvision import datasets

        dataset_type = datasets.CIFAR10 if dataset_name == "cifar10" else datasets.CIFAR100
        base = dataset_type(self.args.data_root, train=True, download=True)
        num_classes = NUM_CLASSES[dataset_name]
        val_per_class = len(base) // 10 // num_classes
        train_indices, val_indices = stratified_split(
            base.targets, num_classes, val_per_class, seed=SEED
        )
        val_indices = _stratified_validation_indices(
            base.targets, val_indices, num_classes,
            VALIDATION_EXAMPLES, seed=SEED + 101,
        )
        val_images = np.ascontiguousarray(base.data[val_indices])
        val_labels = np.asarray(base.targets, dtype=np.int64)[val_indices]
        data = {
            "base": base,
            "train_indices": train_indices,
            "val_indices": val_indices,
            "val_images": val_images,
            "val_labels": val_labels,
            "num_classes": num_classes,
        }
        self.dataset_cache[dataset_name] = data
        return data

    def _model_from_checkpoint(self, model_name, dataset_name, pair_dir):
        import torch

        checkpoint_path = (
            Path(self.args.e2_dir) / dataset_name / model_name /
            f"seed_{SEED}" / "best_fp32.pt"
        )
        summary_path = checkpoint_path.parent / "run_summary.json"
        summary = _read_json(summary_path)
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
        if (
            checkpoint.get("model") != model_name
            or checkpoint.get("dataset") != dataset_name
            or checkpoint.get("seed") != SEED
            or summary.get("profile", "pretrained224") != "pretrained224"
            or summary.get("resolution") != RESOLUTION
        ):
            raise RuntimeError(
                f"Incompatible E2 checkpoint or summary at {checkpoint_path}"
            )
        model = build_model(
            model_name, NUM_CLASSES[dataset_name], pretrained=False
        )
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        pair_dir.mkdir(parents=True, exist_ok=True)
        return model, checkpoint_path, summary

    def _prepare_pair(self, model_name, dataset_name):
        import torch

        pair_dir = self.artifacts / dataset_name / model_name / f"seed_{SEED}"
        data = self._dataset(dataset_name)
        model, checkpoint_path, summary = self._model_from_checkpoint(
            model_name, dataset_name, pair_dir
        )
        fp32_path = pair_dir / "fp32.onnx"
        if not fp32_path.is_file():
            export_onnx(model, str(fp32_path), RESOLUTION, self.args.opset)
        val_logits = _torch_logits(
            model, data["val_images"], torch.device(self.device),
            batch_size=self.args.validation_batch_size,
        )
        model.cpu()
        fp32_accuracy = top1(val_logits, data["val_labels"])
        ref_accuracy = float(summary["best_val_accuracy"])
        pair_meta = {
            "dataset": dataset_name,
            "architecture": model_name,
            "seed": SEED,
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": _sha256_file(checkpoint_path),
            "fp32_onnx": str(fp32_path),
            "validation_examples": len(data["val_labels"]),
            "fp32_validation_accuracy": fp32_accuracy,
            "e2_best_validation_accuracy": ref_accuracy,
            "e2_validation_accuracy_difference_pp": (fp32_accuracy - ref_accuracy) * 100,
            "data": data,
            "pair_dir": pair_dir,
        }
        return pair_meta

    def _candidate_base_row(self, pair, run_id, stage):
        return {
            "run_id": run_id,
            "stage": stage,
            "dataset": pair["dataset"],
            "architecture": pair["architecture"],
            "seed": SEED,
            "worker_process_id": os.getpid(),
            "weight_granularity": "per-channel",
            "status": "FAIL",
            "fp32_validation_accuracy": pair["fp32_validation_accuracy"],
            "checkpoint_path": pair["checkpoint"],
        }

    def _run_ptq(self, pair, stage, method, size, act_type, reduce_range):
        run_id = self._ptq_run_id(
            pair["dataset"], pair["architecture"], method, size, act_type,
            reduce_range,
        )
        artifact = pair["pair_dir"] / f"{run_id}.onnx"
        existing = next(
            (row for row in reversed(self.rows) if row.get("run_id") == run_id),
            None,
        )
        if existing and existing.get("status") in ("PASS", "DEGRADED") and artifact.is_file():
            corrected_status = (
                "PASS"
                if _gate_result(
                    existing, self.args.max_accuracy_loss_pp,
                    self.args.min_quant_kernel_coverage,
                )
                else "DEGRADED"
            )
            if existing.get("status") != corrected_status:
                existing["status"] = corrected_status
                self._save_row(existing)
            print(f"[REUSE] {run_id} (first recorded at {existing.get('stage')})", flush=True)
            return existing
        row = self._candidate_base_row(pair, run_id, stage)
        row.update({
            "calibration_method": method,
            "calibration_size": size,
            "activation_type": act_type,
            "reduce_range": reduce_range,
            "runtime_key": f"{act_type}-rr{int(reduce_range)}",
            "artifact_path": str(artifact),
        })
        self._set_active_run(run_id)
        started = time.perf_counter()
        try:
            data = pair["data"]
            indices = _calibration_indices(
                data["base"].targets,
                data["train_indices"],
                data["num_classes"],
                size,
                seed=SEED + size * 17,
            )
            calib_images = np.ascontiguousarray(data["base"].data[indices])

            def calibration_batches():
                return _prep_batches(
                    calib_images,
                    batch_size=self.args.calibration_batch_size,
                )

            run_ptq(
                pair["fp32_onnx"], str(artifact), calibration_batches,
                per_channel=True, reduce_range=reduce_range,
                act_type=act_type, tmp_dir=str(pair["pair_dir"]),
                calibrate_method=method,
            )
            metrics = _validation_metrics(
                str(artifact), data["val_images"], data["val_labels"],
                pair["fp32_validation_accuracy"],
                batch_size=self.args.validation_batch_size,
            )
            del calib_images, indices
            quantized, fp32 = ort_quantized_kernels(
                str(artifact), str(pair["pair_dir"]), low_memory=True
            )
            qdq_total, qdq_quantized = qdq_coverage(str(artifact))
            kernel_total = quantized + fp32
            kernel_coverage = quantized / kernel_total if kernel_total else None
            qdq_fraction = (
                qdq_quantized / qdq_total if qdq_total else None
            )
            row.update({
                key: value for key, value in metrics.items() if key != "logits"
            })
            row.update({
                "qdq_conv_gemm_coverage": qdq_fraction,
                "ort_quantized_kernels": quantized,
                "ort_fp32_kernels": fp32,
                "ort_quantized_kernel_coverage": kernel_coverage,
                "conversion_or_training_time_sec": time.perf_counter() - started,
                "status": (
                    "PASS"
                    if row["accuracy_loss_pp"]
                    <= self.args.max_accuracy_loss_pp + 1e-9
                    and kernel_coverage is not None
                    and kernel_coverage + 1e-12
                    >= self.args.min_quant_kernel_coverage
                    else "DEGRADED"
                ),
                "note": (
                    f"calibration_indices_seed={SEED + size * 17}; "
                    f"calibration_examples={size}; qdq_conv_gemm="
                    f"{qdq_quantized}/{qdq_total}"
                ),
            })
            del metrics
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as error:
            row["conversion_or_training_time_sec"] = time.perf_counter() - started
            row["note"] = f"{type(error).__name__}: {str(error)[:350]}"
            print(f"[FAIL] {run_id}: {row['note']}", flush=True)
        self._save_row(row)
        print(
            f"[{row['status']}] {run_id} "
            f"val_acc={row.get('validation_accuracy')} "
            f"loss_pp={row.get('accuracy_loss_pp')} "
            f"kernel_coverage={row.get('ort_quantized_kernel_coverage')}",
            flush=True,
        )
        return row

    def _run_qat(self, pair, learning_rate):
        import torch
        from torch.utils.data import DataLoader

        from .baseline_data import CIFARSubset

        run_id = self._qat_run_id(
            pair["dataset"], pair["architecture"], learning_rate
        )
        artifact = pair["pair_dir"] / f"{run_id}.onnx"
        checkpoint_out = pair["pair_dir"] / f"{run_id}.pt"
        existing = next(
            (row for row in reversed(self.rows) if row.get("run_id") == run_id),
            None,
        )
        if existing and existing.get("status") in ("PASS", "DEGRADED") and artifact.is_file():
            corrected_status = (
                "PASS"
                if _gate_result(
                    existing, self.args.max_accuracy_loss_pp,
                    self.args.min_quant_kernel_coverage,
                )
                else "DEGRADED"
            )
            if existing.get("status") != corrected_status:
                existing["status"] = corrected_status
                self._save_row(existing)
            print(f"[RESUME] {run_id}", flush=True)
            return existing
        row = self._candidate_base_row(pair, run_id, "qat_learning_rate")
        row.update({
            "qat_learning_rate": learning_rate,
            "qat_epochs": 1,
            "qat_batch_size": QAT_BATCH_SIZE,
            "artifact_path": str(artifact),
        })
        self._set_active_run(run_id)
        started = time.perf_counter()
        try:
            random.seed(SEED)
            np.random.seed(SEED)
            torch.manual_seed(SEED)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(SEED)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            data = pair["data"]
            train_dataset = CIFARSubset(
                data["base"], data["train_indices"], training=True
            )
            train_loader = DataLoader(
                train_dataset, batch_size=QAT_BATCH_SIZE, shuffle=True,
                num_workers=0,
                pin_memory=self.device == "cuda",
            )
            qat_base, _, _ = self._model_from_checkpoint(
                pair["architecture"], pair["dataset"], pair["pair_dir"]
            )
            qat_model = make_qat_model(qat_base, RESOLUTION)
            qat_model = _move_qat_model_to_device(
                qat_model, torch.device(self.device)
            )
            optimizer = torch.optim.SGD(
                qat_model.parameters(), lr=learning_rate, momentum=0.9,
                weight_decay=1e-4,
            )
            reexport = getattr(self.args, "review_qat_export", False)
            if reexport:
                source = (Path(self.args.qat_source_dir) / "artifacts" /
                          pair["dataset"] / pair["architecture"] /
                          f"seed_{SEED}" / f"{run_id}.pt")
                saved = torch.load(source, map_location="cpu", weights_only=True)
                if (saved.get("dataset") != pair["dataset"]
                        or saved.get("architecture") != pair["architecture"]
                        or saved.get("seed") != SEED
                        or saved.get("qat_learning_rate") != learning_rate
                        or saved.get("qat_epochs") != 1):
                    raise RuntimeError(f"Incompatible QAT source checkpoint: {source}")
                qat_model.load_state_dict(saved["state_dict"], strict=True)
            else:
                train_epoch(
                    qat_model, train_loader, optimizer,
                    torch.device(self.device), RESOLUTION,
                )
            qat_model.apply(torch.ao.quantization.disable_observer)
            qat_model = qat_model.cpu().eval()
            torch.save({
                "experiment": "E3",
                "dataset": pair["dataset"],
                "architecture": pair["architecture"],
                "seed": SEED,
                "qat_learning_rate": learning_rate,
                "qat_epochs": 1,
                "state_dict": {
                    name: tensor.detach().cpu()
                    for name, tensor in qat_model.state_dict().items()
                },
            }, checkpoint_out)
            if reexport:
                from .models import make_qat_inference_model, prepare_qat_eval_model

                eval_model = prepare_qat_eval_model(qat_model)
                comparison_device = torch.device(self.args.qat_comparison_device)
                if comparison_device.type == "cuda":
                    if not torch.cuda.is_available():
                        raise RuntimeError("CUDA fake-quant comparison requested but unavailable.")
                    torch.backends.cuda.matmul.allow_tf32 = False
                    torch.backends.cudnn.allow_tf32 = False
                fake_logits = _torch_logits(
                    eval_model, data["val_images"], comparison_device,
                    batch_size=self.args.validation_batch_size,
                )
                del eval_model
                if comparison_device.type == "cuda":
                    torch.cuda.empty_cache()
                inference_model = make_qat_inference_model(qat_model)
                export_onnx(inference_model, str(artifact), RESOLUTION, self.args.opset)
            else:
                fake_logits = _torch_logits(
                    qat_model, data["val_images"], torch.device("cpu"),
                    batch_size=self.args.validation_batch_size,
                )
                export_onnx(qat_model, str(artifact), RESOLUTION, self.args.opset)
            ort_batches = _prep_batches(
                data["val_images"],
                batch_size=self.args.validation_batch_size,
            )
            ort_output = ort_logits(
                str(artifact), ort_batches, low_memory=True
            )
            validation_accuracy = top1(ort_output, data["val_labels"])
            agreement_score = agreement(ort_output, fake_logits)
            delta_pp = (
                validation_accuracy - pair["fp32_validation_accuracy"]
            ) * 100
            accuracy_loss = max(0.0, -delta_pp)
            quantized, fp32 = ort_quantized_kernels(
                str(artifact), str(pair["pair_dir"]), low_memory=True
            )
            total = quantized + fp32
            kernel_coverage = quantized / total if total else None
            qdq_total, qdq_quantized = qdq_coverage(str(artifact))
            row.update({
                "validation_accuracy": validation_accuracy,
                "accuracy_delta_pp": delta_pp,
                "accuracy_loss_pp": accuracy_loss,
                "qdq_conv_gemm_coverage": (
                    qdq_quantized / qdq_total if qdq_total else None
                ),
                "ort_quantized_kernels": quantized,
                "ort_fp32_kernels": fp32,
                "ort_quantized_kernel_coverage": kernel_coverage,
                "conversion_or_training_time_sec": time.perf_counter() - started,
                "status": (
                    "PASS"
                    if accuracy_loss
                    <= self.args.max_accuracy_loss_pp + 1e-9
                    and kernel_coverage is not None
                    and kernel_coverage + 1e-12
                    >= self.args.min_quant_kernel_coverage
                    else "DEGRADED"
                ),
                "note": (
                    f"converted_vs_fakequant_top1_agreement={agreement_score:.4f}; "
                    f"qdq_conv_gemm={qdq_quantized}/{qdq_total}"
                    + (f"; inference_reference_conversion; source_checkpoint={source}; "
                       f"training_reused=true; fake_quant_comparison_device={comparison_device}"
                       if reexport else "")
                ),
                "checkpoint_path": str(checkpoint_out),
            })
        except Exception as error:
            row["conversion_or_training_time_sec"] = time.perf_counter() - started
            row["note"] = f"{type(error).__name__}: {str(error)[:350]}"
            print(f"[FAIL] {run_id}: {row['note']}", flush=True)
        self._save_row(row)
        print(
            f"[{row['status']}] {run_id} "
            f"val_acc={row.get('validation_accuracy')} "
            f"loss_pp={row.get('accuracy_loss_pp')} "
            f"kernel_coverage={row.get('ort_quantized_kernel_coverage')}",
            flush=True,
        )
        return row

    def run(self):
        if (self.root / "completion_manifest.json").is_file():
            from .e3_review import verify_manifest

            verify_manifest(self.root)
            print("E3 is frozen and verified; no candidates were rerun.", flush=True)
            return
        if getattr(self.args, "review_qat_export", False):
            for model, dataset in QAT_PAIRS:
                for learning_rate in QAT_LEARNING_RATES:
                    self._run_candidate_in_fresh_process(
                        "qat_learning_rate", model, dataset,
                        learning_rate=learning_rate,
                    )
            _atomic_json(self.state_path, {
                "status": "complete", "rows": len(self.rows),
                "note": "Inference conversion review only; no additional training.",
            })
            return
        self.protocol["status"] = "running"
        self.protocol["started_at"] = time.strftime("%Y-%m-%d")
        _atomic_json(self.root / "pilot_protocol.json", self.protocol)
        _atomic_json(self.state_path, {
            "status": "running",
            "completed_rows": len(self.rows),
            "expected_maximum_rows": 76,
            "active_run_id": None,
        })
        pair_specs = [
            (model, dataset)
            for dataset in DATASET_NAMES
            for model in MODEL_NAMES
        ]
        stage1_rows = []
        for model, dataset in pair_specs:
            for method in CALIBRATION_METHODS:
                stage1_rows.append(self._run_candidate_in_fresh_process(
                    "calibration_algorithm", model, dataset,
                    method=method, size=512, act_type="u8",
                ))
        method, method_rankings = select_common_candidate(
            stage1_rows, "calibration_method", CALIBRATION_METHODS,
            self.args.max_accuracy_loss_pp, self.args.min_quant_kernel_coverage,
        )

        stage2_rows = [
            row for row in stage1_rows
            if row.get("calibration_method") == method
        ]
        for model, dataset in pair_specs:
            for size in (128, 2048):
                stage2_rows.append(self._run_candidate_in_fresh_process(
                    "calibration_size", model, dataset,
                    method=method, size=size, act_type="u8",
                ))
        selected_size, size_rankings = select_common_candidate(
            stage2_rows, "calibration_size", CALIBRATION_SIZES,
            self.args.max_accuracy_loss_pp, self.args.min_quant_kernel_coverage,
        )

        stage3_rows = []
        for model, dataset in pair_specs:
            for act_type, reduce_range in RUNTIME_SETTINGS:
                stage3_rows.append(self._run_candidate_in_fresh_process(
                    "runtime_options", model, dataset, method=method,
                    size=selected_size, act_type=act_type,
                    reduce_range=reduce_range,
                ))
        selected_runtime, runtime_rankings = select_common_candidate(
            stage3_rows, "runtime_key",
            [
                f"{act_type}-rr{int(reduce_range)}"
                for act_type, reduce_range in RUNTIME_SETTINGS
            ],
            self.args.max_accuracy_loss_pp, self.args.min_quant_kernel_coverage,
        )
        selected_act, selected_rr = selected_runtime.split("-rr")
        selected_runtime_config = {
            "activation_type": selected_act,
            "reduce_range": bool(int(selected_rr)),
        }

        qat_rows = []
        for model, dataset in QAT_PAIRS:
            for learning_rate in QAT_LEARNING_RATES:
                qat_rows.append(self._run_candidate_in_fresh_process(
                    "qat_learning_rate", model, dataset,
                    learning_rate=learning_rate,
                ))
        # Add a normalized selection key without changing the CSV schema.
        for row in qat_rows:
            row["qat_lr_key"] = str(row.get("qat_learning_rate"))
        selected_lr, qat_rankings = select_common_candidate(
            qat_rows, "qat_lr_key",
            [str(value) for value in QAT_LEARNING_RATES],
            self.args.max_accuracy_loss_pp, self.args.min_quant_kernel_coverage,
            tie_breaker="time",
        )

        decision = {
            "experiment_id": "E3",
            "status": "pilot_complete_settings_require_review",
            "selection_uses": "Validation subset only; no test data loaded or evaluated.",
            "thresholds": {
                "max_accuracy_loss_pp": self.args.max_accuracy_loss_pp,
                "min_ort_quantized_kernel_coverage": self.args.min_quant_kernel_coverage,
            },
            "ptq": {
                "calibration_method": method,
                "calibration_method_rankings": method_rankings,
                "calibration_size": selected_size,
                "calibration_size_rankings": size_rankings,
                **selected_runtime_config,
                "runtime_rankings": runtime_rankings,
                "weight_granularity": "per-channel",
            },
            "qat": {
                "learning_rate": float(selected_lr),
                "learning_rate_rankings": qat_rankings,
                "epochs": "To be selected by E6 validation-only epoch-budget sweep.",
            },
            "caveats": [
                "Pilot screens one existing seed (42) per model-dataset pair; final E4/E5 runs retain all three locked seeds.",
                "The E3 validation subset is stratified and fixed; test data is never read by this runner.",
                "Passing kernel coverage does not demonstrate lower latency; measure that in E9.",
                "A runnable candidate missing either gate is retained and labelled DEGRADED.",
                "The selected settings are recommendations pending review and must be frozen before E4/E5.",
            ],
            "frozen_for_e4_e5": False,
            "execution": {
                "candidate_process_isolation": True,
                "one_candidate_per_process": True,
                "worker_exit_after_each_candidate": True,
                "worker_memory_limit_gib": self.args.max_worker_memory_gb,
                "minimum_free_memory_gib": self.args.min_free_memory_gb,
            },
        }
        _atomic_json(self.root / "selected_settings.json", decision)
        self.protocol["status"] = "pilot_complete_settings_require_review"
        self.protocol["status_fields"] = {
            "ptq_selection": method,
            "calibration_size_selection": selected_size,
            "runtime_selection": selected_runtime_config,
            "qat_learning_rate_selection": float(selected_lr),
            "frozen_for_e4_e5": False,
        }
        self.protocol["completed_at"] = time.strftime("%Y-%m-%d")
        _atomic_json(self.root / "pilot_protocol.json", self.protocol)
        _atomic_json(self.state_path, {
            "status": "complete",
            "rows": len(self.rows),
            "selected_settings": decision,
        })
        print(
            "E3 pilot complete. Candidate settings saved to "
            f"{self.root / 'selected_settings.json'}; review before E4/E5.",
            flush=True,
        )


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--e2-dir", default="./results/e2")
    parser.add_argument("--out-dir", default="./results/e3")
    parser.add_argument("--protocol", default="./results/e3/pilot_protocol.json")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--review-qat-export", action="store_true",
        help="Re-export the four saved E3 QAT checkpoints for inference; no retraining.",
    )
    parser.add_argument("--qat-source-dir", default="./results/e3")
    parser.add_argument(
        "--qat-comparison-device", choices=("cpu", "cuda"), default="cpu",
        help="Device for the corrective fake-quant comparison; deployed ONNX validation always uses CPU.",
    )
    parser.add_argument(
        "--cpu-threads", type=int, default=1,
        help="Limit PyTorch CPU threads to keep the system responsive.",
    )
    parser.add_argument(
        "--calibration-batch-size", type=int, default=8,
        help="Stream calibration images in small batches to limit peak memory.",
    )
    parser.add_argument(
        "--validation-batch-size", type=int, default=4,
        help="Evaluate validation data in small batches to reduce ORT memory.",
    )
    parser.add_argument(
        "--max-worker-memory-gb", type=float,
        default=DEFAULT_WORKER_MEMORY_GB,
        help="Hard per-candidate process memory limit in GiB (Windows).",
    )
    parser.add_argument(
        "--min-free-memory-gb", type=float,
        default=DEFAULT_FREE_MEMORY_RESERVE_GB,
        help="Minimum available system memory to preserve before and during a candidate.",
    )
    parser.add_argument(
        "--retry-failed-stage", action="append", default=[],
        choices=(
            "calibration_algorithm", "calibration_size",
            "runtime_options", "qat_learning_rate",
        ),
        help=(
            "Retry failed candidates only in this stage. By default, "
            "previously failed rows are retained and not rerun."
        ),
    )
    parser.add_argument("--worker-run-id", help=argparse.SUPPRESS)
    parser.add_argument("--worker-job-name", help=argparse.SUPPRESS)
    parser.add_argument("--worker-stage", help=argparse.SUPPRESS)
    parser.add_argument("--worker-model", choices=MODEL_NAMES,
                        help=argparse.SUPPRESS)
    parser.add_argument("--worker-dataset", choices=DATASET_NAMES,
                        help=argparse.SUPPRESS)
    parser.add_argument("--worker-method", choices=CALIBRATION_METHODS,
                        help=argparse.SUPPRESS)
    parser.add_argument("--worker-size", type=int, choices=CALIBRATION_SIZES,
                        help=argparse.SUPPRESS)
    parser.add_argument("--worker-activation-type", choices=("u8", "s8"),
                        help=argparse.SUPPRESS)
    parser.add_argument("--worker-reduce-range", action="store_true",
                        help=argparse.SUPPRESS)
    parser.add_argument("--worker-learning-rate", type=float,
                        choices=QAT_LEARNING_RATES,
                        help=argparse.SUPPRESS)
    parser.add_argument("--max-accuracy-loss-pp", type=float, default=2.0)
    parser.add_argument("--min-quant-kernel-coverage", type=float, default=0.90)
    return parser


def main():
    args = build_parser().parse_args()
    if (args.review_qat_export
            and Path(args.out_dir).resolve() == Path(args.qat_source_dir).resolve()):
        raise ValueError("Corrective QAT exports require a separate --out-dir; preserve the original pilot.")
    if not 0 <= args.max_accuracy_loss_pp <= 100:
        raise ValueError("--max-accuracy-loss-pp must be in [0, 100].")
    if not 0 <= args.min_quant_kernel_coverage <= 1:
        raise ValueError("--min-quant-kernel-coverage must be in [0, 1].")
    if args.cpu_threads < 1:
        raise ValueError("--cpu-threads must be at least 1.")
    if args.calibration_batch_size < 1:
        raise ValueError("--calibration-batch-size must be at least 1.")
    if args.validation_batch_size < 1:
        raise ValueError("--validation-batch-size must be at least 1.")
    if args.max_worker_memory_gb <= 0:
        raise ValueError("--max-worker-memory-gb must be greater than zero.")
    if args.min_free_memory_gb <= 0:
        raise ValueError("--min-free-memory-gb must be greater than zero.")
    if os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.SetPriorityClass.restype = ctypes.c_int
        if not kernel32.SetPriorityClass(
            kernel32.GetCurrentProcess(), 0x00004000
        ):
            error = ctypes.get_last_error()
            raise OSError(error, "Unable to lower E3 process priority.")
    if args.worker_run_id:
        if os.name != "nt":
            raise OSError(
                "E3 candidate workers require Windows Job Object memory limits."
            )
        _verify_worker_job(
            args.worker_job_name,
            int(args.max_worker_memory_gb * GIB),
        )
        available = _available_physical_memory_bytes()
        _check_memory_headroom(
            available,
            0,
            int(args.min_free_memory_gb * GIB),
        )
        import torch

        torch.set_num_threads(args.cpu_threads)
        torch.set_num_interop_threads(1)
        print("E3 worker process priority: below normal.", flush=True)
    print(
        f"E3 resource policy: candidate cap={args.max_worker_memory_gb:g} "
        f"GiB, minimum free system memory="
        f"{args.min_free_memory_gb:g} GiB, calibration batch size="
        f"{args.calibration_batch_size}.",
        flush=True,
    )
    runner = PilotRunner(args)
    if args.worker_run_id:
        runner.device = (
            "cpu" if args.review_qat_export
            else "cuda" if torch.cuda.is_available() else "cpu"
        )
        if not all((
            args.worker_stage, args.worker_model, args.worker_dataset
        )):
            raise ValueError(
                "A worker run requires stage, model, and dataset."
            )
        if args.worker_stage == "qat_learning_rate":
            if args.worker_learning_rate is None:
                raise ValueError(
                    "A QAT worker requires --worker-learning-rate."
                )
            pair = runner._prepare_pair(
                args.worker_model, args.worker_dataset
            )
            result = runner._run_qat(pair, args.worker_learning_rate)
        else:
            if (
                args.worker_method is None
                or args.worker_size is None
                or args.worker_activation_type is None
            ):
                raise ValueError(
                    "A PTQ worker requires method, size, and activation type."
                )
            pair = runner._prepare_pair(
                args.worker_model, args.worker_dataset
            )
            result = runner._run_ptq(
                pair, args.worker_stage, args.worker_method,
                args.worker_size, args.worker_activation_type,
                args.worker_reduce_range,
            )
        if result.get("run_id") != args.worker_run_id:
            raise RuntimeError(
                f"Worker result mismatch: requested {args.worker_run_id}, "
                f"recorded {result.get('run_id')}."
            )
        _atomic_json(runner.state_path, {
            "status": "paused",
            "completed_rows": len(runner.rows),
            "expected_maximum_rows": 76,
            "active_run_id": None,
            "last_run_id": result["run_id"],
            "last_run_status": result["status"],
            "pause_note": "Candidate worker exited; pilot controller may resume.",
        })
    else:
        runner.run()


if __name__ == "__main__":
    main()
