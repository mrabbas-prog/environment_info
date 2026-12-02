"""Lock E9 CPU benchmark settings and run its bounded artifact compatibility smoke check."""
import argparse
import csv
import datetime
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np

ARCHES = ("resnet18", "mobilenet_v2", "shufflenet_v2_x1_0", "efficientnet_b0")
DATASETS = ("cifar10", "cifar100")
SEEDS = (42, 123, 2026)
ARTIFACTS = ("fp32", "ptq_int8", "qat_int8", "fp16")


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5))).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def artifact_catalog(root):
    catalog = []
    for dataset in DATASETS:
        for arch in ARCHES:
            for seed in SEEDS:
                pair = f"{dataset}-{arch}-s{seed}"
                source_runs = {
                    "fp32": (f"E8-{pair}", root / "results/e8/runs" / f"E8-{pair}" / "fp32.onnx",
                             root / "results/e8/runs" / f"E8-{pair}" / "result.json"),
                    "fp16": (f"E8-{pair}", root / "results/e8/runs" / f"E8-{pair}" / "fp16.onnx",
                             root / "results/e8/runs" / f"E8-{pair}" / "result.json"),
                    "ptq_int8": (f"E4-{pair}", root / "results/e4/runs" / f"E4-{pair}" / "int8_ptq.onnx",
                                 root / "results/e4/runs" / f"E4-{pair}" / "result.json"),
                    "qat_int8": (f"E5-qat-{pair}", root / "results/e5/runs" / f"E5-qat-{pair}" / "qat_int8.onnx",
                                 root / "results/e5/runs" / f"E5-qat-{pair}" / "result.json"),
                }
                for kind in ARTIFACTS:
                    source_id, path, result_path = source_runs[kind]
                    if not path.is_file() or not result_path.is_file():
                        raise FileNotFoundError(f"E9 candidate artifact or result missing: {path}")
                    source_result = read_json(result_path)
                    catalog.append({
                        "artifact_id": f"E9-{pair}-{kind}", "dataset": dataset,
                        "architecture": arch, "seed": seed, "artifact_type": kind,
                        "source_run_id": source_id,
                        "source_status": source_result.get("status"),
                        "path": path.relative_to(root).as_posix(),
                        "sha256": sha256(path), "bytes": path.stat().st_size,
                    })
    return catalog


def scientific_protocol(root):
    e0 = read_json(root / "results/e0/env_report.json")
    catalog = artifact_catalog(root)
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_model": e0["cpu"]["model"],
        "physical_cores": e0["cpu"]["physical_cores"],
        "logical_processors": e0["cpu"]["logical_processors"],
        "ram_bytes": e0["cpu"]["ram_bytes"],
        "onnxruntime": importlib.metadata.version("onnxruntime"),
        "onnx": importlib.metadata.version("onnx"),
        "numpy": importlib.metadata.version("numpy"),
    }
    if env["onnxruntime"] != "1.30.0":
        raise RuntimeError(f"E9 lock expects ONNX Runtime 1.30.0, found {env['onnxruntime']}.")
    config = {
        "scope": "CPU efficiency comparison of matched E2 FP32, E4 PTQ INT8, E5 QAT INT8, and E8 FP16 ONNX artifacts",
        "candidate_artifact_count": len(catalog),
        "thread_conditions": [
            {"name": "one_thread", "intra_op_num_threads": 1},
            {"name": "all_physical_cores", "intra_op_num_threads": e0["cpu"]["physical_cores"]},
        ],
        "inter_op_num_threads": 1,
        "provider": "CPUExecutionProvider only",
        "execution_mode": "ORT_SEQUENTIAL",
        "graph_optimization": "ORT_ENABLE_ALL",
        "cpu_memory_arena": "enabled (ONNX Runtime default)",
        "memory_pattern": "enabled (ONNX Runtime default)",
        "input": {
            "shape": [1, 3, 224, 224], "dtype": "float32",
            "preprocessing": "E2/E8-equivalent resize 32x32 to 224x224, bilinear align_corners=False, ImageNet normalization; outside timed intervals",
            "batch1_test_id": 0, "throughput_test_ids": list(range(32)),
        },
        "session_design": {
            "independent_process_per_session": True,
            "repetitions_per_artifact_thread_pair": 5,
            "sequential": True,
            "randomized_round_order_seed": 9009,
            "upper_bound_sessions": len(catalog) * 2 * 5,
            "actual_sessions": "10 per CPU-smoke-supported artifact; unsupported artifacts logged and excluded",
        },
        "latency": {
            "batch_size": 1, "warmup_calls": 25, "timed_calls": 100,
            "metrics": ["median_ms", "p95_ms"],
            "timer": "perf_counter_ns around session.run; output materialization included; preprocessing and session creation excluded",
        },
        "throughput": {
            "batch_size": 32, "warmup_batches": 3, "timed_batches": 10,
            "metric": "images_per_second = timed_batches * batch_size / elapsed_seconds",
            "timer": "perf_counter_ns around all timed session.run calls; preprocessing excluded",
        },
        "memory": {
            "method": "Windows GetProcessMemoryInfo PROCESS_MEMORY_COUNTERS_EX in each isolated session process",
            "metrics": ["PeakWorkingSetSize MiB", "PeakPagefileUsage MiB", "PrivateUsage MiB"],
            "scope": "absolute process peak including Python and ONNX Runtime; session initialization and inference",
        },
        "session_startup": "Record InferenceSession creation milliseconds separately; exclude from inference latency and throughput.",
        "idle_policy": {
            "sequential_only": True,
            "machine_setup": "AC power, fixed Windows power plan across all runs, close CPU-heavy applications, no downloads/updates/training, allow 2 minutes idle before each round",
            "baseline": "Measure system CPU for 30 seconds before each of five rounds; start a round only if average CPU utilization is <=10%; otherwise wait and retry, recording waits.",
            "contamination": "Pause the round if a competing workload starts; repeat affected session with a new repetition ID and preserve the invalid observation.",
        },
        "smoke_test": {
            "purpose": "E9-0 compatibility screen only; not a performance measurement",
            "candidate_count": len(catalog),
            "provider": "CPUExecutionProvider only", "threads": 1,
            "input": "synthetic zero tensor, batch 1, shape [1,3,224,224], float32",
            "acceptance": "Session creates, one inference returns [1,num_classes] finite outputs; PASS and DEGRADED source labels do not affect eligibility.",
        },
        "reporting": {
            "session_level": "Keep all 100 batch-1 samples and per-session summaries; aggregate five independent sessions by median and IQR.",
            "comparisons": "Compare artifact types only within matching dataset, architecture and seed. Report one-thread and six-thread conditions separately.",
            "energy": "Not measured; do not infer energy from latency.",
            "accuracy": "Not retuned or benchmarked; compatibility output shape/finite check only. Existing test metrics are report-only.",
            "unsupported": "Retain artifact and error in compatibility report; exclude unsupported artifact from timed session count.",
        },
    }
    files = [
        "results/e0/env_report.json", "results/e4/protocol.json", "results/e4/completion_manifest.json",
        "results/e5/protocol.json", "results/e5/completion_manifest.json",
        "results/e8/protocol.json", "results/e8/completion_manifest.json",
        "results/e3/audits/data_manifest.json", "src/quantbench/e8_fp16.py",
        "src/quantbench/e9_protocol.py", "e9_main_cpu.py",
        "data/cifar-10-batches-py/test_batch", "data/cifar-100-python/test",
    ]
    inputs = [{"path": f, "sha256": sha256(root / f)} for f in files]
    scientific = {"experiment": "E9-0", "config": config, "environment": env,
                  "artifacts": catalog, "inputs": inputs}
    return {**scientific, "signature": digest(scientific), "locked_at": now(),
            "status": "locked_pending_smoke_test"}


def session_options(ort, threads):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_cpu_mem_arena = True
    opts.enable_mem_pattern = True
    opts.log_severity_level = 3
    return opts


def smoke_test(protocol, root):
    import onnxruntime as ort
    records = []
    tensor = np.zeros((1, 3, 224, 224), dtype=np.float32)
    for artifact in protocol["artifacts"]:
        started = time.perf_counter_ns()
        record = {k: artifact[k] for k in ("artifact_id", "dataset", "architecture", "seed", "artifact_type", "path", "sha256")}
        try:
            if sha256(root / artifact["path"]) != artifact["sha256"]:
                raise RuntimeError("Artifact hash changed after E9-0 protocol lock.")
            sess = ort.InferenceSession(str(root / artifact["path"]), session_options(ort, 1),
                providers=["CPUExecutionProvider"])
            if sess.get_providers() != ["CPUExecutionProvider"]:
                raise RuntimeError(f"Unexpected provider chain: {sess.get_providers()}")
            output = sess.run(None, {sess.get_inputs()[0].name: tensor})[0]
            expected = 10 if artifact["dataset"] == "cifar10" else 100
            if output.shape != (1, expected) or not np.isfinite(output).all():
                raise RuntimeError(f"Invalid output: shape={output.shape}, finite={bool(np.isfinite(output).all())}")
            record.update({"status": "CPU_SUPPORTED", "output_shape": list(output.shape),
                           "smoke_session_ms": (time.perf_counter_ns() - started) / 1e6,
                           "error": ""})
            del sess, output
        except Exception as exc:
            record.update({"status": "CPU_UNSUPPORTED", "output_shape": None,
                           "smoke_session_ms": (time.perf_counter_ns() - started) / 1e6,
                           "error": f"{type(exc).__name__}: {str(exc)[:600]}"})
        records.append(record)
        print(f"[{record['status']}] {record['artifact_id']}", flush=True)
    return records


def verify_locked_inputs(protocol, root):
    scientific = {k: protocol[k] for k in ("experiment", "config", "environment", "artifacts", "inputs")}
    if digest(scientific) != protocol.get("signature"):
        raise RuntimeError("E9-0 protocol signature is invalid; refusing to use a modified lock.")
    for item in protocol["inputs"]:
        if sha256(root / item["path"]) != item["sha256"]:
            raise RuntimeError(f"Locked E9 input changed: {item['path']}")
    for item in protocol["artifacts"]:
        if sha256(root / item["path"]) != item["sha256"]:
            raise RuntimeError(f"Locked E9 candidate changed: {item['path']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="results/e9")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    root = Path(args.repo_root).resolve()
    out = Path(args.out_dir)
    if args.status:
        state_path = out / "state.json"
        print(json.dumps(read_json(state_path) if state_path.exists() else {"status": "not_started"}, indent=2))
        return
    out.mkdir(parents=True, exist_ok=True)
    protocol_path = out / "protocol.json"
    if args.prepare:
        protocol = scientific_protocol(root)
        if protocol_path.exists():
            old = read_json(protocol_path)
            if old.get("signature") != protocol["signature"]:
                raise RuntimeError("An E9-0 protocol is already locked with a different signature; preserving it.")
            protocol = old
        else:
            protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        state = {"status": protocol["status"], "candidate_artifacts": len(protocol["artifacts"]),
                 "upper_bound_sessions": protocol["config"]["session_design"]["upper_bound_sessions"],
                 "updated_at": now()}
        (out / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        print(f"E9-0 protocol locked: {len(protocol['artifacts'])} artifacts; up to {state['upper_bound_sessions']} sessions.")
        return
    if args.smoke_test:
        if not protocol_path.exists():
            raise RuntimeError("Lock E9-0 with --prepare before running the compatibility smoke test.")
        protocol = read_json(protocol_path)
        csv_path = out / "records" / "e9_0_smoke.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        verify_locked_inputs(protocol, root)
        fields = ["artifact_id", "dataset", "architecture", "seed", "artifact_type", "path", "sha256",
                  "status", "output_shape", "smoke_session_ms", "error"]
        existing = {}
        if csv_path.exists():
            with csv_path.open("r", newline="", encoding="utf-8") as stream:
                existing = {row["artifact_id"]: row for row in csv.DictReader(stream)}
        pending = [a for a in protocol["artifacts"]
                   if a["artifact_id"] not in existing or existing[a["artifact_id"]].get("sha256") != a["sha256"]]
        if not csv_path.exists():
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                csv.DictWriter(stream, fieldnames=fields).writeheader()
        for artifact in pending:
            one = smoke_test({"artifacts": [artifact]}, root)[0]
            with csv_path.open("a", newline="", encoding="utf-8") as stream:
                csv.DictWriter(stream, fieldnames=fields).writerow(one)
        with csv_path.open("r", newline="", encoding="utf-8") as stream:
            records = list(csv.DictReader(stream))
        if len(records) != len(protocol["artifacts"]):
            raise RuntimeError(f"Smoke record count {len(records)} does not match catalog {len(protocol['artifacts'])}.")
        supported = sum(r["status"] == "CPU_SUPPORTED" for r in records)
        unsupported = len(records) - supported
        protocol["smoke_test_result"] = {"completed_at": now(), "supported": supported,
            "unsupported": unsupported, "records_path": csv_path.relative_to(out.parent).as_posix(),
            "records_sha256": sha256(csv_path)}
        protocol["status"] = "locked_with_smoke_results"
        protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        state = {"status": "e9_0_complete", "candidate_artifacts": len(records),
            "cpu_supported_artifacts": supported, "cpu_unsupported_artifacts": unsupported,
            "planned_sessions": supported * 2 * 5, "maximum_sessions": len(records) * 2 * 5,
            "updated_at": now()}
        (out / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        manifest = {"experiment": "E9-0", "status": "complete", "completed_at": now(),
            "protocol_signature": protocol["signature"], "files": [
                {"path": "results/e9/protocol.json", "sha256": sha256(protocol_path)},
                {"path": "results/e9/records/e9_0_smoke.csv", "sha256": sha256(csv_path)},
                {"path": "results/e9/state.json", "sha256": sha256(out / "state.json")},
            ]}
        (out / "completion_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"E9-0 smoke complete: {supported} CPU-supported, {unsupported} unsupported; "
              f"up to {supported * 10} timed sessions remain for E9.")
        return
    parser.print_help()


if __name__ == "__main__":
    main()
