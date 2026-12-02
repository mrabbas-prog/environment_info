"""Resumable CPU benchmark runner for the locked E9 protocol."""
import argparse
import ctypes
import csv
import datetime as dt
import json
import math
import pickle
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from quantbench.e9_protocol import read_json, sha256, verify_locked_inputs

SESSION_FIELDS = [
    "artifact_id", "artifact_type", "dataset", "architecture", "seed",
    "artifact_path", "artifact_sha256", "artifact_bytes", "thread_condition",
    "intra_op_num_threads", "repetition", "attempt", "status",
    "session_start_ms", "latency_median_ms", "latency_p95_ms",
    "throughput_images_per_second", "peak_working_set_mib",
    "peak_pagefile_mib", "private_usage_mib", "latency_samples_ms",
    "error", "completed_at",
]
SAMPLE_FIELDS = ["artifact_id", "thread_condition", "intra_op_num_threads",
                 "repetition", "attempt", "sample_index", "latency_ms"]
IDLE_FIELDS = ["round", "attempt", "idle_wait_seconds", "cpu_samples_mean_pct",
               "cpu_samples_max_pct", "decision", "recorded_at"]


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=5))).isoformat()


def append_csv(path, fields, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def read_csv(path):
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def cifar_test_images(root, dataset, ids):
    source = (root / "data/cifar-10-batches-py/test_batch" if dataset == "cifar10"
              else root / "data/cifar-100-python/test")
    with source.open("rb") as stream:
        raw = pickle.load(stream, encoding="bytes")
    data = raw.get(b"data", raw.get("data"))
    if data is None:
        raise RuntimeError(f"CIFAR test file has no data array: {source}")
    images = np.asarray(data, dtype=np.uint8).reshape(-1, 3, 32, 32)
    return np.ascontiguousarray(images[np.asarray(ids, dtype=np.int64)])


def _resize_axis_weights(input_size, output_size):
    source = (np.arange(output_size, dtype=np.float32) + 0.5) * (input_size / output_size) - 0.5
    source = np.maximum(source, 0.0)
    lower = np.floor(source).astype(np.int64)
    upper = np.minimum(lower + 1, input_size - 1)
    weight = (source - lower).astype(np.float32)
    return lower, upper, weight


def prep_images(images):
    """PyTorch bilinear align_corners=False equivalent for CIFAR 32x32 to 224x224."""
    value = images.astype(np.float32) / np.float32(255.0)
    y0, y1, wy = _resize_axis_weights(32, 224)
    x0, x1, wx = _resize_axis_weights(32, 224)
    vertical = value[:, :, y0, :] * (1.0 - wy[None, None, :, None]) + value[:, :, y1, :] * wy[None, None, :, None]
    resized = vertical[:, :, :, x0] * (1.0 - wx[None, None, None, :]) + vertical[:, :, :, x1] * wx[None, None, None, :]
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    return np.ascontiguousarray((resized - mean) / std, dtype=np.float32)


def session_options(ort, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(threads)
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.enable_cpu_mem_arena = True
    options.enable_mem_pattern = True
    options.log_severity_level = 3
    return options


class _ProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t)]


def process_memory_mib():
    if platform.system() != "Windows":
        raise RuntimeError("E9 protocol memory collection requires Windows GetProcessMemoryInfo.")
    from ctypes import wintypes
    counters = _ProcessMemoryCountersEx()
    counters.cb = ctypes.sizeof(counters)
    psapi = ctypes.WinDLL("Psapi.dll")
    get_memory = psapi.GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessMemoryCountersEx), wintypes.DWORD]
    get_memory.restype = wintypes.BOOL
    ok = get_memory(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    if not ok:
        raise ctypes.WinError()
    mib = float(1024 * 1024)
    return {"peak_working_set_mib": counters.PeakWorkingSetSize / mib,
            "peak_pagefile_mib": counters.PeakPagefileUsage / mib,
            "private_usage_mib": counters.PrivateUsage / mib}


def worker(root, artifact, threads, repetition, attempt, smoke=False):
    import onnxruntime as ort
    if sha256(root / artifact["path"]) != artifact["sha256"]:
        raise RuntimeError("Candidate artifact hash differs from the locked catalog.")
    test_ids = [0, *range(32)]
    images = prep_images(cifar_test_images(root, artifact["dataset"], test_ids))
    batch1 = images[:1]
    batch32 = images[1:]
    started = time.perf_counter_ns()
    session = ort.InferenceSession(str(root / artifact["path"]), session_options(ort, threads),
                                   providers=["CPUExecutionProvider"])
    startup_ms = (time.perf_counter_ns() - started) / 1e6
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"Unexpected provider chain: {session.get_providers()}")
    input_name = session.get_inputs()[0].name
    expected = 10 if artifact["dataset"] == "cifar10" else 100
    warmups = 1 if smoke else 25
    timed = 2 if smoke else 100
    for _ in range(warmups):
        out = session.run(None, {input_name: batch1})[0]
    if out.shape != (1, expected) or not np.isfinite(out).all():
        raise RuntimeError(f"Invalid batch-1 output shape or values: {out.shape}")
    latencies = []
    for _ in range(timed):
        tick = time.perf_counter_ns()
        out = session.run(None, {input_name: batch1})[0]
        latencies.append((time.perf_counter_ns() - tick) / 1e6)
        if out.shape != (1, expected) or not np.isfinite(out).all():
            raise RuntimeError("Nonfinite or incorrectly shaped timed inference output.")
    throughput_warmups = 1 if smoke else 3
    throughput_batches = 1 if smoke else 10
    for _ in range(throughput_warmups):
        batch_out = session.run(None, {input_name: batch32})[0]
    if batch_out.shape != (32, expected) or not np.isfinite(batch_out).all():
        raise RuntimeError(f"Invalid batch-32 output shape or values: {batch_out.shape}")
    throughput_start = time.perf_counter_ns()
    for _ in range(throughput_batches):
        batch_out = session.run(None, {input_name: batch32})[0]
    elapsed = (time.perf_counter_ns() - throughput_start) / 1e9
    if batch_out.shape != (32, expected) or not np.isfinite(batch_out).all():
        raise RuntimeError("Nonfinite or incorrectly shaped batch-32 output.")
    memory = process_memory_mib()
    return {"artifact_id": artifact["artifact_id"], "thread_condition": "one_thread" if threads == 1 else "all_physical_cores",
            "intra_op_num_threads": threads, "repetition": repetition, "attempt": attempt,
            "status": "PASS", "session_start_ms": startup_ms,
            "latency_median_ms": float(np.median(latencies)),
            "latency_p95_ms": float(np.percentile(latencies, 95)),
            "throughput_images_per_second": throughput_batches * 32 / elapsed,
            "peak_working_set_mib": memory["peak_working_set_mib"],
            "peak_pagefile_mib": memory["peak_pagefile_mib"],
            "private_usage_mib": memory["private_usage_mib"],
            "latency_samples_ms": latencies, "error": "", "completed_at": now()}


def _worker_cli(args):
    root = Path(args.repo_root).resolve()
    protocol = read_json(root / "results/e9/protocol.json")
    artifact = next(a for a in protocol["artifacts"] if a["artifact_id"] == args.worker_artifact)
    result = worker(root, artifact, args.worker_threads, args.worker_repetition,
                    args.worker_attempt, args.smoke_worker)
    print(json.dumps(result, separators=(",", ":")))


def _cpu_baseline(round_id, logs_path):
    import psutil
    idle_wait = 120
    time.sleep(idle_wait)
    attempt = 0
    while True:
        attempt += 1
        samples = [psutil.cpu_percent(interval=1) for _ in range(30)]
        mean_cpu = float(np.mean(samples))
        max_cpu = float(max(samples))
        decision = "START" if mean_cpu <= 10.0 else "WAIT"
        append_csv(logs_path, IDLE_FIELDS, {"round": round_id, "attempt": attempt,
                    "idle_wait_seconds": idle_wait, "cpu_samples_mean_pct": mean_cpu,
                    "cpu_samples_max_pct": max_cpu, "decision": decision, "recorded_at": now()})
        print(f"[E9 IDLE] round={round_id} cpu_mean={mean_cpu:.1f}% max={max_cpu:.1f}% {decision}", flush=True)
        if decision == "START":
            return
        idle_wait = 30
        time.sleep(idle_wait)


def write_summary(rows, path, protocol):
    successful = [r for r in rows if r.get("status") == "PASS"]
    groups = {}
    for row in successful:
        key = (row["artifact_id"], row["thread_condition"])
        groups.setdefault(key, []).append(row)
    lines = ["# E9 CPU benchmark status", "", f"Updated: {now()}", "",
             f"Successful independent sessions: {len(successful)} / {protocol['config']['session_design']['upper_bound_sessions']}",
             f"Session records, including failures and retries: {len(rows)}", "",
             "| Artifact | Threads | Successful repeats | Median of session latency medians (ms) | Median throughput (images/s) |",
             "|---|---:|---:|---:|---:|"]
    for (artifact_id, condition), group in sorted(groups.items()):
        medians = [float(r["latency_median_ms"]) for r in group]
        rates = [float(r["throughput_images_per_second"]) for r in group]
        lines.append(f"| {artifact_id} | {group[0]['intra_op_num_threads']} ({condition}) | {len(group)} | {np.median(medians):.4f} | {np.median(rates):.2f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_one(root, artifact, threads, repetition, attempt, records_path, samples_path):
    command = [sys.executable, str(root / "e9_run_cpu.py"), "--worker",
               "--repo-root", str(root), "--worker-artifact", artifact["artifact_id"],
               "--worker-threads", str(threads), "--worker-repetition", str(repetition),
               "--worker-attempt", str(attempt)]
    started = time.perf_counter()
    try:
        proc = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError((proc.stderr or proc.stdout or f"worker exit {proc.returncode}")[-1600:])
        result = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        result = {"artifact_id": artifact["artifact_id"],
                  "thread_condition": "one_thread" if threads == 1 else "all_physical_cores",
                  "intra_op_num_threads": threads, "repetition": repetition,
                  "attempt": attempt, "status": "FAIL", "error": f"{type(exc).__name__}: {str(exc)[:1600]}",
                  "completed_at": now(), "latency_samples_ms": []}
    result.update({"artifact_type": artifact["artifact_type"], "dataset": artifact["dataset"],
                   "architecture": artifact["architecture"], "seed": artifact["seed"],
                   "artifact_path": artifact["path"], "artifact_sha256": artifact["sha256"],
                   "artifact_bytes": artifact["bytes"]})
    result["worker_wall_seconds"] = time.perf_counter() - started
    latencies = result.pop("latency_samples_ms", [])
    result["latency_samples_ms"] = json.dumps(latencies, separators=(",", ":"))
    append_csv(records_path, SESSION_FIELDS + ["worker_wall_seconds"], result)
    for index, latency in enumerate(latencies, 1):
        append_csv(samples_path, SAMPLE_FIELDS, {"artifact_id": artifact["artifact_id"],
                    "thread_condition": result["thread_condition"], "intra_op_num_threads": threads,
                    "repetition": repetition, "attempt": attempt, "sample_index": index,
                    "latency_ms": latency})
    print(f"[E9 {result['status']}] {artifact['artifact_id']} threads={threads} rep={repetition} attempt={attempt}"
          + (f" median={result.get('latency_median_ms', 0):.4f} ms" if result["status"] == "PASS" else ""), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="run one reduced, non-study measurement smoke session")
    parser.add_argument("--run", action="store_true", help="run all remaining E9 timed sessions")
    parser.add_argument("--confirm-machine-ready", action="store_true",
                        help="confirm AC power, fixed power plan, and no competing workload")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-artifact", help=argparse.SUPPRESS)
    parser.add_argument("--worker-threads", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--worker-repetition", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--worker-attempt", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--smoke-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = Path(args.repo_root).resolve()
    out = root / "results/e9"
    if args.worker:
        _worker_cli(args)
        return
    if args.status:
        state_path = out / "benchmark_state.json"
        state = read_json(state_path) if state_path.exists() else {"status": "runner_ready_no_sessions"}
        rows = read_csv(out / "records/session_results.csv")
        successes = {(r["artifact_id"], r["intra_op_num_threads"], r["repetition"])
                     for r in rows if r["status"] == "PASS"}
        state["successful_sessions"] = len(successes)
        state["record_rows"] = len(rows)
        state["failed_attempts"] = sum(r["status"] == "FAIL" for r in rows)
        print(json.dumps(state, indent=2))
        return
    if not args.smoke and not args.run:
        parser.print_help()
        return
    protocol_path = out / "protocol.json"
    if not protocol_path.exists():
        raise RuntimeError("E9 protocol is missing; finish E9-0 first.")
    protocol = read_json(protocol_path)
    verify_locked_inputs(protocol, root)
    if args.smoke:
        artifact = protocol["artifacts"][0]
        command = [sys.executable, str(root / "e9_run_cpu.py"), "--worker", "--smoke-worker",
                   "--repo-root", str(root), "--worker-artifact", artifact["artifact_id"],
                   "--worker-threads", "1", "--worker-repetition", "0", "--worker-attempt", "0"]
        proc = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Runner smoke failed: {(proc.stderr or proc.stdout)[-1600:]}")
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        smoke_path = out / "records/e9_runner_smoke.json"
        smoke_path.write_text(json.dumps({"purpose": "runner measurement smoke; excluded from E9 results",
            "protocol_signature": protocol["signature"], "result": result}, indent=2) + "\n", encoding="utf-8")
        print(f"E9 runner smoke passed: {result['artifact_id']}, batch-1 and batch-32; excluded from study records.")
        return
    if not args.confirm_machine_ready:
        raise RuntimeError("Before --run, close CPU-heavy apps, connect AC power, keep the Windows power plan fixed, and pass --confirm-machine-ready.")
    records_path = out / "records/session_results.csv"
    samples_path = out / "records/latency_samples.csv"
    idle_path = out / "records/idle_log.csv"
    rows = read_csv(records_path)
    passed = {(r["artifact_id"], int(r["intra_op_num_threads"]), int(r["repetition"]))
              for r in rows if r["status"] == "PASS"}
    max_attempt = {}
    for row in rows:
        key = (row["artifact_id"], int(row["intra_op_num_threads"]), int(row["repetition"]))
        max_attempt[key] = max(max_attempt.get(key, 0), int(row["attempt"]))
    artifacts = protocol["artifacts"]
    conditions = protocol["config"]["thread_conditions"]
    pairs = [(artifact, int(condition["intra_op_num_threads"]))
             for artifact in artifacts for condition in conditions]
    random.Random(protocol["config"]["session_design"]["randomized_round_order_seed"]).shuffle(pairs)
    state_path = out / "benchmark_state.json"
    state = {"experiment": "E9", "status": "running", "protocol_signature": protocol["signature"],
             "planned_sessions": len(pairs) * 5, "updated_at": now()}
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    for repetition in range(1, 6):
        pending = [(artifact, threads) for artifact, threads in pairs
                   if (artifact["artifact_id"], threads, repetition) not in passed]
        if not pending:
            continue
        print(f"[E9 ROUND] {repetition}/5; {len(pending)} sessions pending", flush=True)
        _cpu_baseline(repetition, idle_path)
        for artifact, threads in pending:
            key = (artifact["artifact_id"], threads, repetition)
            attempt = max_attempt.get(key, 0) + 1
            result = run_one(root, artifact, threads, repetition, attempt, records_path, samples_path)
            max_attempt[key] = attempt
            if result["status"] == "PASS":
                passed.add(key)
    rows = read_csv(records_path)
    successful = {(r["artifact_id"], int(r["intra_op_num_threads"]), int(r["repetition"]))
                  for r in rows if r["status"] == "PASS"}
    state.update({"status": "complete" if len(successful) == 960 else "complete_with_failures",
                  "successful_sessions": len(successful), "record_rows": len(rows),
                  "failed_attempts": sum(r["status"] == "FAIL" for r in rows), "updated_at": now()})
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    write_summary(rows, out / "summary.md", protocol)
    print(f"E9 run pass finished: {len(successful)}/960 sessions successful; rerun --run to retry missing sessions.")


if __name__ == "__main__":
    main()
