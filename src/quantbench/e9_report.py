"""Create reproducible E9 aggregate tables and an integrity report."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from quantbench.e9_protocol import read_json


def _read_rows(path):
    with Path(path).open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _quantile(values, percentile):
    return float(np.percentile(values, percentile))


def _median(values):
    return float(np.median(values))


def _write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(root):
    root = Path(root).resolve()
    base = root / "results/e9"
    records = base / "records"
    protocol = read_json(base / "protocol.json")
    state = read_json(base / "benchmark_state.json")
    rows = _read_rows(records / "session_results.csv")
    latency_rows = _read_rows(records / "latency_samples.csv")
    idle_rows = _read_rows(records / "idle_log.csv")
    if state.get("status") != "complete" or len(rows) != 960:
        raise RuntimeError("E9 is not complete at its frozen 960-session scope.")
    if any(row["status"] != "PASS" for row in rows):
        raise RuntimeError("E9 contains non-PASS session records; inspect before aggregating.")
    if len(latency_rows) != 96000:
        raise RuntimeError("E9 expected 100 batch-1 samples for each of 960 sessions.")
    if state.get("protocol_signature") != protocol.get("signature"):
        raise RuntimeError("E9 benchmark state references a different protocol signature.")
    if len({(row["artifact_id"], row["intra_op_num_threads"], row["repetition"]) for row in rows}) != 960:
        raise RuntimeError("E9 session keys are not unique across the complete design.")
    if {row["artifact_id"] for row in rows} != {row["artifact_id"] for row in protocol["artifacts"]}:
        raise RuntimeError("E9 session artifact IDs do not match the locked catalog.")
    sample_groups = defaultdict(list)
    for sample in latency_rows:
        sample_groups[(sample["artifact_id"], sample["intra_op_num_threads"],
                       sample["repetition"], sample["attempt"])].append(float(sample["latency_ms"]))
    if len(sample_groups) != 960 or any(len(values) != 100 for values in sample_groups.values()):
        raise RuntimeError("E9 raw latency samples are not complete at 100 samples per session.")
    if any(not np.isfinite(value) or value <= 0 for values in sample_groups.values() for value in values):
        raise RuntimeError("E9 latency samples contain invalid values.")
    for row in rows:
        sample_key = (row["artifact_id"], row["intra_op_num_threads"], row["repetition"], row["attempt"])
        if abs(float(row["latency_median_ms"]) - _median(sample_groups[sample_key])) > 0.03:
            raise RuntimeError("Stored session median does not match its raw latency samples.")
    if len(idle_rows) != 5 or any(row["decision"] != "START" or float(row["cpu_samples_mean_pct"]) > 10 for row in idle_rows):
        raise RuntimeError("E9 round idle gate records are incomplete or failed.")

    numeric = ("seed", "artifact_bytes", "intra_op_num_threads", "repetition", "attempt",
               "session_start_ms", "latency_median_ms", "latency_p95_ms",
               "throughput_images_per_second", "peak_working_set_mib", "peak_pagefile_mib",
               "private_usage_mib")
    for row in rows:
        for field in numeric:
            row[field] = int(row[field]) if field in ("seed", "artifact_bytes", "intra_op_num_threads", "repetition", "attempt") else float(row[field])
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["architecture"], row["artifact_type"],
                row["intra_op_num_threads"])].append(row)

    condition_rows = []
    for key, group in sorted(groups.items()):
        if len(group) != 15:
            raise RuntimeError("Expected 15 sessions in condition group {}".format(key))
        fields = {
            "dataset": key[0], "architecture": key[1], "artifact_type": key[2],
            "intra_op_num_threads": key[3], "sessions": len(group),
            "artifact_size_bytes": group[0]["artifact_bytes"],
        }
        columns = (
            ("latency_median_ms", "latency_median_ms"),
            ("latency_p95_ms", "session_p95_median_ms"),
            ("throughput_images_per_second", "throughput_median_images_per_sec"),
            ("peak_working_set_mib", "peak_working_set_median_mib"),
            ("peak_pagefile_mib", "peak_pagefile_median_mib"),
            ("private_usage_mib", "private_usage_median_mib"),
            ("session_start_ms", "session_start_median_ms"),
        )
        for source, label in columns:
            values = [row[source] for row in group]
            fields[label] = _median(values)
            fields[label + "_q1"] = _quantile(values, 25)
            fields[label + "_q3"] = _quantile(values, 75)
        condition_rows.append(fields)
    _write_csv(records / "summary_by_condition.csv", condition_rows)

    index = {(row["dataset"], row["architecture"], row["seed"], row["artifact_type"],
              row["intra_op_num_threads"], row["repetition"]): row for row in rows}
    paired_rows = []
    for method in ("ptq_int8", "qat_int8", "fp16"):
        for threads in (1, 6):
            latency_ratios, throughput_ratios = [], []
            for dataset in ("cifar10", "cifar100"):
                for architecture in ("resnet18", "mobilenet_v2", "shufflenet_v2_x1_0", "efficientnet_b0"):
                    for seed in (42, 123, 2026):
                        for repetition in range(1, 6):
                            method_row = index[(dataset, architecture, seed, method, threads, repetition)]
                            fp32_row = index[(dataset, architecture, seed, "fp32", threads, repetition)]
                            latency_ratios.append(method_row["latency_median_ms"] / fp32_row["latency_median_ms"])
                            throughput_ratios.append(method_row["throughput_images_per_second"] / fp32_row["throughput_images_per_second"])
            item = {"artifact_type": method, "intra_op_num_threads": threads,
                    "matched_session_pairs": len(latency_ratios)}
            for label, values in (("latency_ratio_vs_fp32", latency_ratios),
                                  ("throughput_ratio_vs_fp32", throughput_ratios)):
                item[label + "_median"] = _median(values)
                item[label + "_q1"] = _quantile(values, 25)
                item[label + "_q3"] = _quantile(values, 75)
            paired_rows.append(item)
    _write_csv(records / "paired_method_ratios.csv", paired_rows)

    pooled = []
    for method in ("fp32", "ptq_int8", "qat_int8", "fp16"):
        for threads in (1, 6):
            group = [row for row in rows if row["artifact_type"] == method and row["intra_op_num_threads"] == threads]
            pooled.append({"artifact_type": method, "threads": threads, "rows": group,
                           "latency": _median([x["latency_median_ms"] for x in group]),
                           "p95": _median([x["latency_p95_ms"] for x in group]),
                           "throughput": _median([x["throughput_images_per_second"] for x in group]),
                           "size": _median([x["artifact_bytes"] for x in group]),
                           "memory": _median([x["peak_working_set_mib"] for x in group])})
    lines = ["# E9 CPU benchmark results", "",
             "Completed: {}".format(state["updated_at"]), "",
             "## Completion and integrity", "",
             "All 960 planned independent sessions completed (96 artifacts × two thread settings × five repeats). There is one PASS row per session condition and no failed attempts. The latency file contains 96,000 samples (100 per session); stored session medians were checked against those samples. All five idle checks passed the frozen mean CPU threshold of 10%.", "",
             "The full session, raw latency, and idle records are in `records/session_results.csv`, `records/latency_samples.csv`, and `records/idle_log.csv`.", "",
             "## Pooled descriptive results", "",
             "Each row pools 120 sessions (24 checkpoints × five repeats). Architectures differ, so use the matched ratios below for method comparisons. Latency and throughput IQRs, and model-specific results, are in `records/summary_by_condition.csv`.", "",
             "| Artifact type | Threads | Batch-1 median ms (session p95 median) | Batch-32 throughput images/s | Artifact size MiB | Peak working set MiB |",
             "|---|---:|---:|---:|---:|---:|"]
    for item in pooled:
        lines.append("| {} | {} | {:.3f} ({:.3f}) | {:.1f} | {:.2f} | {:.1f} |".format(
            item["artifact_type"], item["threads"], item["latency"], item["p95"],
            item["throughput"], item["size"] / 1048576, item["memory"]))
    lines += ["", "## Paired performance ratios versus FP32", "",
              "Each ratio pairs method and FP32 by dataset, architecture, seed, thread setting, and repetition (120 pairs per row). Latency ratio below 1 means lower latency; throughput ratio above 1 means higher throughput. IQR is across paired session ratios; these are descriptive, not significance tests.", "",
              "| Method | Threads | Pairs | Latency ratio median [Q1, Q3] | Throughput ratio median [Q1, Q3] |",
              "|---|---:|---:|---:|---:|"]
    for row in paired_rows:
        lines.append("| {} | {} | {} | {:.3f} [{:.3f}, {:.3f}] | {:.3f} [{:.3f}, {:.3f}] |".format(
            row["artifact_type"], row["intra_op_num_threads"], row["matched_session_pairs"],
            row["latency_ratio_vs_fp32_median"], row["latency_ratio_vs_fp32_q1"], row["latency_ratio_vs_fp32_q3"],
            row["throughput_ratio_vs_fp32_median"], row["throughput_ratio_vs_fp32_q1"], row["throughput_ratio_vs_fp32_q3"]))
    lines += ["", "Interpretation: PTQ INT8 shows the clearest pooled CPU efficiency gain. QAT INT8 is slower than paired FP32 at the median despite its INT8 representation. FP16 roughly matches FP32 median latency and throughput while reducing artifact file size. Variation across architectures remains substantial, so these pooled results do not apply uniformly to every model.", "",
              "E9 did not measure accuracy or energy. E8 GPU latency is a separate result. For E10, use paired predictions and the E9 per-condition records; 960 sessions are not 960 independent model checkpoints.", ""]
    (base / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return {"session_rows": len(rows), "latency_samples": len(latency_rows),
            "condition_groups": len(condition_rows), "paired_groups": len(paired_rows),
            "idle_checks": len(idle_rows)}


if __name__ == "__main__":
    print(json.dumps(analyze(Path.cwd()), indent=2))
