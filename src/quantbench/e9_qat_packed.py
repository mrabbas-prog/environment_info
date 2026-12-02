"""Create and benchmark a size-faithful, inference-only packed QAT QDQ export.

The original E5 artifacts and E9 results are immutable inputs. This is a
supplemental E9 rerun of the 24 QAT models only (240 CPU sessions).
"""
import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

from .e9_protocol import now, read_json, sha256

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/e9_qat_packed"
PROTOCOL_PATH = OUT / "protocol.json"
SESSION_FIELDS = [
    "artifact_id", "artifact_type", "dataset", "architecture", "seed",
    "artifact_path", "artifact_sha256", "artifact_bytes", "thread_condition",
    "intra_op_num_threads", "repetition", "attempt", "status", "session_start_ms",
    "latency_median_ms", "latency_p95_ms", "throughput_images_per_second",
    "peak_working_set_mib", "peak_pagefile_mib", "private_usage_mib",
    "latency_samples_ms", "error", "completed_at", "worker_wall_seconds",
]
SAMPLE_FIELDS = ["artifact_id", "thread_condition", "intra_op_num_threads",
                 "repetition", "attempt", "sample_index", "latency_ms"]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _attr(node, key, default):
    for attr in node.attribute:
        if attr.name == key:
            import onnx
            return onnx.helper.get_attribute_value(attr)
    return default


def pack_qdq_weights(source, destination):
    """Replace constant float -> QuantizeLinear -> DequantizeLinear weights.

    The int8 values use ONNX round-to-nearest-even and saturation semantics;
    the QAT scales/zero-points and all graph operations remain unchanged.
    """
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(source), load_external_data=True)
    initializers = {item.name: item for item in model.graph.initializer}
    users = {}
    for node in model.graph.node:
        for name in node.input:
            users.setdefault(name, []).append(node)
    remove_q_outputs = set()
    replacements = {}
    converted = []
    for q in model.graph.node:
        if q.op_type != "QuantizeLinear" or not q.input or q.input[0] not in initializers:
            continue
        weight_name = q.input[0]
        weight_users = users.get(weight_name, [])
        if (len(weight_users) != 1 or weight_users[0].op_type != "QuantizeLinear"
                or weight_users[0].output[0] != q.output[0]):
            raise ValueError(f"Weight initializer has unsupported additional users: {weight_name}")
        weight = numpy_helper.to_array(initializers[weight_name])
        if weight.dtype != np.float32:
            continue
        q_users = users.get(q.output[0], [])
        if len(q_users) != 1 or q_users[0].op_type != "DequantizeLinear":
            continue
        dq = q_users[0]
        if len(q.input) < 3 or len(dq.input) < 3 or dq.input[0] != q.output[0]:
            raise ValueError(f"Unsupported weight QDQ pattern for {weight_name}")
        if q.input[1:3] != dq.input[1:3]:
            raise ValueError(f"Q/DQ parameters differ for {weight_name}")
        def constant_value(name, seen=None):
            seen = set() if seen is None else seen
            if name in seen:
                return None
            seen.add(name)
            if name in initializers:
                return numpy_helper.to_array(initializers[name])
            producer = next((node for node in model.graph.node if name in node.output), None)
            if producer is not None and producer.op_type == "Identity" and producer.input:
                return constant_value(producer.input[0], seen)
            return None

        scale_value = constant_value(q.input[1])
        zero_value = constant_value(q.input[2])
        if scale_value is None or zero_value is None:
            raise ValueError(f"Dynamic weight quantization parameters for {weight_name}")
        scale = scale_value.astype(np.float32, copy=False)
        zero = zero_value
        if zero.dtype != np.int8 or not np.all(zero == 0):
            raise ValueError(f"Expected symmetric signed-int8 weights for {weight_name}")
        if np.any(scale <= 0) or not np.isfinite(scale).all():
            raise ValueError(f"Invalid quantization scale for {weight_name}")
        if scale.ndim == 0:
            broadcast = scale
        elif scale.ndim == 1:
            axis = int(_attr(q, "axis", 1))
            if axis < 0:
                axis += weight.ndim
            if axis < 0 or axis >= weight.ndim or weight.shape[axis] != scale.size:
                raise ValueError(f"Unsupported per-axis scale for {weight_name}")
            shape = [1] * weight.ndim
            shape[axis] = scale.size
            broadcast = scale.reshape(shape)
        else:
            raise ValueError(f"Unsupported scale rank for {weight_name}: {scale.shape}")
        quantized = np.clip(np.rint(weight / broadcast), -128, 127).astype(np.int8)
        replacements[weight_name] = numpy_helper.from_array(quantized, name=weight_name)
        remove_q_outputs.add(q.output[0])
        converted.append({"initializer": weight_name, "shape": list(weight.shape),
                          "elements": int(weight.size), "bytes_fp32": int(weight.nbytes),
                          "bytes_int8": int(quantized.nbytes), "axis": int(_attr(q, "axis", 1))})
        # Q output now disappears; feed the pre-quantized int8 initializer to DQ.
        dq.input[0] = weight_name

    if not converted:
        raise ValueError(f"No constant QDQ weights found in {source}")
    kept_nodes = [node for node in model.graph.node
                  if not (node.op_type == "QuantizeLinear" and node.output[0] in remove_q_outputs)]
    del model.graph.node[:]
    model.graph.node.extend(kept_nodes)
    kept_initializers = [item for item in model.graph.initializer if item.name not in replacements]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_initializers)
    model.graph.initializer.extend(replacements.values())
    props = {item.key: item.value for item in model.metadata_props}
    props["quantbench.qat_weight_export"] = "int8_initializers_with_original_qat_qdq_scales_v1"
    del model.metadata_props[:]
    for key, value in sorted(props.items()):
        item = model.metadata_props.add()
        item.key, item.value = key, value
    onnx.checker.check_model(model)
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(destination))
    return converted


def _test_inputs(root, dataset, ids):
    import pickle
    from .e9_benchmark import prep_images
    source = root / ("data/cifar-10-batches-py/test_batch" if dataset == "cifar10"
                     else "data/cifar-100-python/test")
    with source.open("rb") as stream:
        data = pickle.load(stream, encoding="bytes")[b"data"]
    images = np.asarray(data, dtype=np.uint8).reshape(-1, 3, 32, 32)
    return prep_images(np.ascontiguousarray(images[np.asarray(ids, dtype=np.int64)]))


def check_equivalence(root, source, packed, dataset):
    import onnxruntime as ort
    from .e9_benchmark import session_options
    ids = np.linspace(0, 9999, 128, dtype=np.int64)
    inputs = _test_inputs(root, dataset, ids)
    options = session_options(ort, 1)
    original = ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
    rewritten = ort.InferenceSession(str(packed), options, providers=["CPUExecutionProvider"])
    input_a, input_b = original.get_inputs()[0].name, rewritten.get_inputs()[0].name
    a = original.run(None, {input_a: inputs})[0]
    b = rewritten.run(None, {input_b: inputs})[0]
    max_abs = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
    agreement = float(np.mean(a.argmax(1) == b.argmax(1)))
    if not np.isfinite(b).all() or agreement != 1.0 or max_abs > 1e-4:
        raise RuntimeError(f"Packed QAT equivalence failed: max_abs={max_abs}, top1={agreement}")
    return {"examples": len(ids), "max_abs_logit_delta": max_abs,
            "top1_agreement": agreement, "source_bytes": Path(source).stat().st_size,
            "packed_bytes": Path(packed).stat().st_size}


def prepare(root):
    source_protocol = read_json(root / "results/e9/protocol.json")
    if source_protocol.get("experiment") != "E9-0":
        raise RuntimeError("Original E9 protocol is missing or malformed.")
    from .e9_protocol import verify_locked_inputs
    verify_locked_inputs(source_protocol, root)
    state = read_json(root / "results/e9/benchmark_manifest.json")
    if state.get("status") != "complete" or state.get("successful_sessions") != 960:
        raise RuntimeError("The source E9 benchmark must be complete before the amendment.")
    e9_catalog = {item["artifact_type"] + ":" + item["dataset"] + ":" + item["architecture"] + ":" + str(item["seed"]): item
                  for item in source_protocol["artifacts"]}
    catalog, source_hashes, conversions, equivalence = [], {}, [], []
    for item in source_protocol["artifacts"]:
        if item["artifact_type"] != "qat_int8":
            continue
        source = root / item["path"]
        run_id = f"E5-qat-{item['dataset']}-{item['architecture']}-s{item['seed']}"
        destination = root / "results/e9_qat_packed/artifacts" / run_id / "qat_int8_packed.onnx"
        source_hashes[item["artifact_id"]] = sha256(source)
        converted = pack_qdq_weights(source, destination)
        parity = check_equivalence(root, source, destination, item["dataset"])
        conversions.append({"artifact_id": item["artifact_id"], "source_path": item["path"],
                            "source_sha256": source_hashes[item["artifact_id"]],
                            "packed_path": destination.relative_to(root).as_posix(),
                            "packed_sha256": sha256(destination), "packed_bytes": destination.stat().st_size,
                            "source_bytes": source.stat().st_size, "weight_initializers": converted})
        equivalence.append({"artifact_id": item["artifact_id"], **parity})
        catalog.append({"artifact_id": item["artifact_id"].replace("E9-", "E9QAT-packed-"),
                        "artifact_type": "qat_int8_packed", "dataset": item["dataset"],
                        "architecture": item["architecture"], "seed": item["seed"],
                        "source_artifact_id": item["artifact_id"],
                        "path": destination.relative_to(root).as_posix(),
                        "sha256": sha256(destination), "bytes": destination.stat().st_size})
    if len(catalog) != 24:
        raise RuntimeError(f"Expected 24 QAT artifacts, found {len(catalog)}")
    e9_cfg = source_protocol["config"]
    protocol = {
        "experiment": "E9-QAT-packed-supplement",
        "purpose": "Inference-only INT8 initializer packing amendment to evaluate export-format effects on E9 CPU measurements.",
        "source_e9_signature": source_protocol["signature"],
        "source_e9_manifest_sha256": sha256(root / "results/e9/benchmark_manifest.json"),
        "source_e5_protocol_sha256": sha256(root / "results/e5/protocol.json"),
        "export": "Constant weight QuantizeLinear operations are evaluated offline with ONNX round-to-nearest-even and INT8 saturation; original scales, zero points, DequantizeLinear nodes, activation graph, learned weights, and model parameters are retained. No retraining or recalibration.",
        "equivalence": equivalence,
        "weight_conversion": conversions,
        "artifacts": catalog,
        "benchmark_config": {"thread_conditions": e9_cfg["thread_conditions"],
                              "inter_op_num_threads": e9_cfg["inter_op_num_threads"],
                              "provider": e9_cfg["provider"], "execution_mode": e9_cfg["execution_mode"],
                              "graph_optimization": e9_cfg["graph_optimization"],
                              "latency": e9_cfg["latency"], "throughput": e9_cfg["throughput"],
                              "memory": e9_cfg["memory"], "idle_policy": e9_cfg["idle_policy"],
                              "repetitions": 5, "round_order_seed": e9_cfg["session_design"]["randomized_round_order_seed"],
                              "planned_sessions": 240},
        "locked_inputs": [],
    }
    lock_paths = ["src/quantbench/e9_qat_packed.py", "src/quantbench/e9_benchmark.py",
                  "src/quantbench/e9_protocol.py", "results/e9/protocol.json",
                  "results/e9/benchmark_manifest.json", "results/e5/protocol.json"]
    lock_paths += [entry["path"] for entry in catalog]
    protocol["locked_inputs"] = [{"path": p, "sha256": sha256(root / p)} for p in lock_paths]
    protocol["signature"] = digest(protocol)
    OUT.mkdir(parents=True, exist_ok=True)
    if PROTOCOL_PATH.exists():
        old = read_json(PROTOCOL_PATH)
        if old.get("signature") != protocol["signature"]:
            raise RuntimeError("An existing packed-QAT amendment differs; preserving its outputs.")
    else:
        write_json(PROTOCOL_PATH, protocol)
    write_json(OUT / "conversion_report.json", {"protocol_signature": protocol["signature"],
               "weight_conversion": conversions, "equivalence": equivalence})
    write_json(OUT / "state.json", {"experiment": protocol["experiment"], "status": "prepared",
               "planned_sessions": 240, "completed_sessions": 0, "updated_at": now()})
    return protocol


def verify(protocol, root):
    body = dict(protocol)
    recorded = body.pop("signature")
    if digest(body) != recorded:
        raise RuntimeError("Packed-QAT protocol signature is invalid.")
    for item in protocol["locked_inputs"]:
        path = root / item["path"]
        if not path.is_file() or sha256(path) != item["sha256"]:
            raise RuntimeError(f"Locked amendment input changed: {item['path']}")


def append_csv(path, fields, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _worker(protocol, root, artifact_id, threads, repetition, attempt):
    from .e9_benchmark import worker
    artifact = next(item for item in protocol["artifacts"] if item["artifact_id"] == artifact_id)
    result = worker(root, artifact, threads, repetition, attempt)
    print(json.dumps(result, separators=(",", ":")))


def run_session(root, artifact, threads, repetition, attempt):
    condition = "one_thread" if threads == 1 else "all_physical_cores"
    command = [sys.executable, str(root / "e9_qat_rebenchmark.py"), "--worker",
               "--worker-artifact", artifact["artifact_id"], "--worker-threads", str(threads),
               "--worker-repetition", str(repetition), "--worker-attempt", str(attempt)]
    import time
    started = time.perf_counter()
    try:
        proc = subprocess.run(command, cwd=root, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError((proc.stderr or proc.stdout)[-1600:])
        row = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        row = {"artifact_id": artifact["artifact_id"], "status": "FAIL",
               "error": f"{type(exc).__name__}: {str(exc)[:1600]}", "latency_samples_ms": []}
    row.update({"artifact_type": artifact["artifact_type"], "dataset": artifact["dataset"],
                "architecture": artifact["architecture"], "seed": artifact["seed"],
                "artifact_path": artifact["path"], "artifact_sha256": artifact["sha256"],
                "artifact_bytes": artifact["bytes"], "thread_condition": condition,
                "intra_op_num_threads": threads, "repetition": repetition, "attempt": attempt,
                "worker_wall_seconds": time.perf_counter() - started})
    return row


def write_summary(root, protocol):
    rows = list(csv.DictReader((OUT / "records/session_results.csv").open(encoding="utf-8")))
    original = list(csv.DictReader((root / "results/e9/records/session_results.csv").open(encoding="utf-8")))
    orig = {(r["dataset"], r["architecture"], r["seed"], r["intra_op_num_threads"], r["repetition"]): r
            for r in original if r["artifact_type"] == "qat_int8" and r["status"] == "PASS"}
    passed = [r for r in rows if r["status"] == "PASS"]
    details = []
    for row in passed:
        key = (row["dataset"], row["architecture"], row["seed"], row["intra_op_num_threads"], row["repetition"])
        before = orig.get(key)
        if not before:
            continue
        details.append({"dataset": row["dataset"], "architecture": row["architecture"],
                        "seed": row["seed"], "threads": row["intra_op_num_threads"],
                        "repetition": row["repetition"], "original_size_bytes": int(before["artifact_bytes"]),
                        "packed_size_bytes": int(row["artifact_bytes"]),
                        "original_latency_median_ms": float(before["latency_median_ms"]),
                        "packed_latency_median_ms": float(row["latency_median_ms"]),
                        "original_throughput_images_per_second": float(before["throughput_images_per_second"]),
                        "packed_throughput_images_per_second": float(row["throughput_images_per_second"])})
    with (OUT / "records/paired_export_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = list(details[0]) if details else []
        if fields:
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(details)
    lines = ["# E9 packed-QAT export amendment", "",
             f"Completed sessions: {len(passed)} / 240.", "",
             "This is a supplemental, inference-only export-format comparison. The original E5 QAT checkpoints, E5 predictions, and completed E9 records remain unchanged.", "",
             "The amendment stores QAT weight tensors as signed INT8 initializers and retains the QAT scales, zero points, and DequantizeLinear graph. It does not retrain, recalibrate, or change activation quantization. The conversion report records numerical parity checks.", "",
             "Per-session comparisons against the corresponding original QAT sessions are in `records/paired_export_comparison.csv`."]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="pack QAT weights, verify equivalence, and lock the supplemental protocol")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--confirm-machine-ready", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-artifact", help=argparse.SUPPRESS)
    parser.add_argument("--worker-threads", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--worker-repetition", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--worker-attempt", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = ROOT
    if args.prepare:
        protocol = prepare(root)
        print(json.dumps({"status": "prepared", "protocol_signature": protocol["signature"],
                          "planned_sessions": 240, "equivalent_artifacts": len(protocol["artifacts"])}))
        return
    if not PROTOCOL_PATH.is_file():
        raise RuntimeError("Run e9_qat_rebenchmark.py --prepare before status or benchmarking.")
    protocol = read_json(PROTOCOL_PATH)
    verify(protocol, root)
    if args.worker:
        _worker(protocol, root, args.worker_artifact, args.worker_threads,
                args.worker_repetition, args.worker_attempt)
        return
    state_path = OUT / "state.json"
    state = read_json(state_path) if state_path.exists() else {"status": "prepared", "completed_sessions": 0}
    if args.status:
        print(json.dumps(state, indent=2)); return
    if not args.run:
        parser.print_help(); return
    if not args.confirm_machine_ready:
        raise RuntimeError("E9 requires AC power, a fixed power plan, an idle CPU, and no competing workload; pass --confirm-machine-ready only when those conditions hold.")
    from .e9_benchmark import _cpu_baseline
    records = OUT / "records/session_results.csv"
    samples = OUT / "records/latency_samples.csv"
    idle = OUT / "records/idle_log.csv"
    rows = list(csv.DictReader(records.open(encoding="utf-8"))) if records.exists() else []
    passed = {(r["artifact_id"], int(r["intra_op_num_threads"]), int(r["repetition"]))
              for r in rows if r["status"] == "PASS"}
    attempts = {}
    for row in rows:
        key = (row["artifact_id"], int(row["intra_op_num_threads"]), int(row["repetition"]))
        attempts[key] = max(attempts.get(key, 0), int(row["attempt"]))
    pairs = [(a, int(c["intra_op_num_threads"])) for a in protocol["artifacts"]
             for c in protocol["benchmark_config"]["thread_conditions"]]
    random.Random(protocol["benchmark_config"]["round_order_seed"]).shuffle(pairs)
    state = {"experiment": protocol["experiment"], "status": "running", "planned_sessions": 240,
             "completed_sessions": len(passed), "protocol_signature": protocol["signature"], "updated_at": now()}
    write_json(state_path, state)
    for repetition in range(1, 6):
        pending = [(a, t) for a, t in pairs if (a["artifact_id"], t, repetition) not in passed]
        if not pending:
            continue
        print(f"[E9QAT ROUND] {repetition}/5; {len(pending)} sessions pending", flush=True)
        _cpu_baseline(repetition, idle)
        for artifact, threads in pending:
            key = (artifact["artifact_id"], threads, repetition)
            attempt = attempts.get(key, 0) + 1
            row = run_session(root, artifact, threads, repetition, attempt)
            attempts[key] = attempt
            latencies = row.pop("latency_samples_ms", [])
            row["latency_samples_ms"] = json.dumps(latencies, separators=(",", ":"))
            append_csv(records, SESSION_FIELDS, row)
            for i, latency in enumerate(latencies, 1):
                append_csv(samples, SAMPLE_FIELDS, {"artifact_id": row["artifact_id"],
                    "thread_condition": row["thread_condition"], "intra_op_num_threads": threads,
                    "repetition": repetition, "attempt": attempt, "sample_index": i,
                    "latency_ms": latency})
            if row["status"] == "PASS":
                passed.add(key)
            state["completed_sessions"] = len(passed); state["updated_at"] = now()
            write_json(state_path, state)
            print(f"[E9QAT {row['status']}] {artifact['artifact_id']} threads={threads} rep={repetition}", flush=True)
    state["status"] = "complete" if len(passed) == 240 else "complete_with_failures"
    state["updated_at"] = now(); write_json(state_path, state)
    write_summary(root, protocol)
    files = [PROTOCOL_PATH, state_path, OUT / "conversion_report.json", OUT / "records/session_results.csv",
             OUT / "records/latency_samples.csv", idle, OUT / "records/paired_export_comparison.csv", OUT / "summary.md"]
    manifest = {"experiment": protocol["experiment"], "status": state["status"],
                "successful_sessions": len(passed), "planned_sessions": 240,
                "protocol_signature": protocol["signature"],
                "files": [{"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size,
                           "sha256": sha256(p)} for p in files if p.exists()],
                "updated_at": now()}
    write_json(OUT / "completion_manifest.json", manifest)
    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
