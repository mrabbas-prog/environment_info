"""Safely amend E7b runner provenance and retry only failed conditions."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "src"))

from quantbench.e3_pilot import (GIB, _atomic_json, _available_physical_memory_bytes,
    _read_json, _sha256_file)
from quantbench.e4_ptq import file_record, verify_files
from quantbench.e7b_ptq import digest, run_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="results/e7b")
    parser.add_argument("--max-worker-memory-gb", type=float, default=6.)
    parser.add_argument("--min-free-memory-gb", type=float, default=5.)
    args = parser.parse_args()
    if min(args.max_worker_memory_gb, args.min_free_memory_gb) <= 0:
        raise ValueError("Worker memory cap and free-RAM reserve must be positive.")
    required = (args.max_worker_memory_gb + args.min_free_memory_gb) * GIB
    free = _available_physical_memory_bytes()
    if free < required:
        raise MemoryError(f"E7b retry needs {required/GIB:.2f} GiB free; currently {free/GIB:.2f} GiB.")

    root = (REPO / args.out_dir).resolve()
    protocol_path = root / "protocol.json"
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Missing frozen E7b protocol: {protocol_path}")
    protocol = _read_json(protocol_path)
    if protocol.get("experiment") != "E7b":
        raise RuntimeError("The output directory does not contain an E7b protocol.")
    scientific_keys = ("experiment", "config", "runs", "software", "inputs", "data_files")
    if protocol.get("signature") != digest({k: protocol[k] for k in scientific_keys}):
        raise RuntimeError("E7b protocol signature is invalid; refusing recovery.")
    expected_ids = {spec["run_id"] for spec in run_grid()}
    if {spec["run_id"] for spec in protocol["runs"]} != expected_ids:
        raise RuntimeError("E7b protocol does not match the registered 24-run grid.")
    failed_ids = []
    state_path = root / "state.json"
    controller_state = _read_json(state_path) if state_path.is_file() else {}
    for spec in protocol["runs"]:
        result_path = root / "runs" / spec["run_id"] / "result.json"
        if not result_path.is_file():
            run_dir = result_path.parent
            run_dir.mkdir(parents=True, exist_ok=True)
            was_active = controller_state.get("active_run_id") == spec["run_id"]
            interruption = ("System shutdown interrupted this condition before its result was committed. "
                "It will be rerun from the beginning." if was_active else
                "No result was committed for this registered condition; it will be rerun.")
            result = {"experiment": "E7b", **{k: spec[k] for k in (
                "run_id", "pair_id", "dataset", "architecture", "seed",
                "calibration_method", "calibration_size", "draw_seed", "weight_granularity")},
                "signature": digest({"protocol": protocol["signature"], "run": spec["run_id"]}),
                "status": "FAIL", "completed_at": datetime.datetime.now().astimezone().isoformat(),
                "error": interruption}
            result["content_sha256"] = digest(result)
            _atomic_json(result_path, result)
            print(f"Marked interrupted condition for retry: {spec['run_id']}", flush=True)
            failed_ids.append(spec["run_id"])
            continue
        result = _read_json(result_path)
        if result.get("content_sha256") != digest({k: v for k, v in result.items() if k != "content_sha256"}):
            raise RuntimeError(f"Existing result checksum mismatch: {result_path}")
        if result.get("status") == "FAIL":
            failed_ids.append(spec["run_id"])
    if not failed_ids:
        print("E7b has no failed conditions to retry.")
        return 0

    manifest_path = root / "completion_manifest.json"
    archived_manifest = None
    previous_manifest_signature = None
    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        if manifest.get("signature") != protocol["signature"]:
            raise RuntimeError("Completion manifest and E7b protocol signatures differ.")
        verify_files(manifest["files"])
        history = root / "history"
        history.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        archived_manifest = history / f"completion_manifest_before_retry_{stamp}.json"
        archived_manifest.write_bytes(manifest_path.read_bytes())
        previous_manifest_signature = manifest["signature"]

    source_path = REPO / "src/quantbench/e7b_ptq.py"
    source_hash = _sha256_file(source_path)
    source_entry = next((item for item in protocol["inputs"]
                         if Path(item["path"]).resolve() == source_path.resolve()), None)
    if source_entry is None:
        raise RuntimeError("The E7b runner is not listed in the frozen protocol inputs.")
    old_source_hash = source_entry["sha256"]
    old_signature = protocol["signature"]
    amended = old_source_hash != source_hash
    if amended:
        source_entry["sha256"] = source_hash
        protocol["signature"] = digest({k: protocol[k] for k in scientific_keys})
        _atomic_json(protocol_path, protocol)

    # Rebind existing result records to the amended protocol. Their metrics and
    # output files stay byte-for-byte unchanged.
    for spec in protocol["runs"]:
        result_path = root / "runs" / spec["run_id"] / "result.json"
        if not result_path.is_file():
            raise RuntimeError(f"Missing existing E7b result: {result_path}")
        result = _read_json(result_path)
        content_hash = result.get("content_sha256")
        if content_hash != digest({k: v for k, v in result.items() if k != "content_sha256"}):
            raise RuntimeError(f"Existing result checksum mismatch: {result_path}")
        result["signature"] = digest({"protocol": protocol["signature"], "run": spec["run_id"]})
        result["content_sha256"] = digest({k: v for k, v in result.items() if k != "content_sha256"})
        _atomic_json(result_path, result)

    amendment_path = root / "protocol_amendments.json"
    amendments = _read_json(amendment_path) if amendment_path.is_file() else []
    if amended:
        amendments.append({"recorded_at": datetime.datetime.now().astimezone().isoformat(),
            "reason": "Recovery controller changes required updating the runner input hash; fixed scientific settings and run grid are unchanged.",
            "input_path": str(source_path), "previous_input_sha256": old_source_hash,
            "current_input_sha256": source_hash, "previous_signature": old_signature,
            "current_signature": protocol["signature"],
            "retry_worker_cap_gib": args.max_worker_memory_gb,
            "system_reserve_gib": args.min_free_memory_gb,
            "recovery_launcher_sha256": _sha256_file(Path(__file__))})
        _atomic_json(amendment_path, amendments)

    sessions_path = root / "retry_sessions.json"
    sessions = _read_json(sessions_path) if sessions_path.is_file() else []
    sessions.append({"started_at": datetime.datetime.now().astimezone().isoformat(),
        "reason": "resume after shutdown or retry incomplete conditions",
        "prior_manifest": str(archived_manifest.relative_to(REPO)) if archived_manifest else None,
        "prior_manifest_sha256": _sha256_file(archived_manifest) if archived_manifest else None,
        "prior_manifest_signature": previous_manifest_signature,
        "failed_run_ids": failed_ids, "worker_cap_gib": args.max_worker_memory_gb,
        "system_reserve_gib": args.min_free_memory_gb})
    _atomic_json(sessions_path, sessions)
    if archived_manifest:
        manifest_path.unlink()

    command = [sys.executable, str(REPO / "e7b_main_ptq.py"), "--retry-failed",
        "--max-worker-memory-gb", str(args.max_worker_memory_gb),
        "--min-free-memory-gb", str(args.min_free_memory_gb), "--out-dir", str(root)]
    print(f"Retrying {len(failed_ids)} failed conditions; available RAM {free/GIB:.2f} GiB, "
          f"worker cap {args.max_worker_memory_gb:g} GiB, reserve {args.min_free_memory_gb:g} GiB.", flush=True)
    completed = subprocess.run(command, cwd=REPO, check=False)

    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        tracked = {item["path"] for item in manifest["files"]}
        extra_files = [amendment_path, sessions_path, root / "records/attempts.jsonl"]
        if (root / "history").is_dir():
            extra_files.extend(p for p in (root / "history").rglob("*") if p.is_file())
        for run_dir in (root / "runs").iterdir():
            history_dir = run_dir / "history"
            if run_dir.is_dir() and history_dir.is_dir():
                extra_files.extend(p for p in history_dir.rglob("*") if p.is_file())
        for path in extra_files:
            if path.is_file():
                record = file_record(path)
                if record["path"] not in tracked:
                    manifest["files"].append(record)
                    tracked.add(record["path"])
        _atomic_json(manifest_path, manifest)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
