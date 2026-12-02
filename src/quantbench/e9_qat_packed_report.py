"""Report paired E9 results for the packed QAT inference-export amendment."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/e9_qat_packed"


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    original = read_csv(ROOT / "results/e9/records/session_results.csv")
    packed = read_csv(OUT / "records/session_results.csv")
    key = lambda row: (row["dataset"], row["architecture"], row["seed"],
                       row["intra_op_num_threads"], row["repetition"])
    original_by_type = {(r["artifact_type"], *key(r)): r for r in original if r["status"] == "PASS"}
    packed_rows = [r for r in packed if r["status"] == "PASS"]
    pairs = []
    for row in packed_rows:
        fp32 = original_by_type[("fp32", *key(row))]
        old_qat = original_by_type[("qat_int8", *key(row))]
        pairs.append({
            "dataset": row["dataset"], "architecture": row["architecture"], "seed": row["seed"],
            "threads": int(row["intra_op_num_threads"]), "repetition": int(row["repetition"]),
            "fp32_latency_median_ms": float(fp32["latency_median_ms"]),
            "original_qat_latency_median_ms": float(old_qat["latency_median_ms"]),
            "packed_qat_latency_median_ms": float(row["latency_median_ms"]),
            "fp32_throughput_images_per_second": float(fp32["throughput_images_per_second"]),
            "original_qat_throughput_images_per_second": float(old_qat["throughput_images_per_second"]),
            "packed_qat_throughput_images_per_second": float(row["throughput_images_per_second"]),
            "fp32_peak_working_set_mib": float(fp32["peak_working_set_mib"]),
            "original_qat_peak_working_set_mib": float(old_qat["peak_working_set_mib"]),
            "packed_qat_peak_working_set_mib": float(row["peak_working_set_mib"]),
            "fp32_size_bytes": int(fp32["artifact_bytes"]),
            "original_qat_size_bytes": int(old_qat["artifact_bytes"]),
            "packed_qat_size_bytes": int(row["artifact_bytes"]),
            "packed_vs_fp32_latency_ratio": float(row["latency_median_ms"]) / float(fp32["latency_median_ms"]),
            "packed_vs_original_qat_latency_ratio": float(row["latency_median_ms"]) / float(old_qat["latency_median_ms"]),
            "packed_vs_fp32_throughput_ratio": float(row["throughput_images_per_second"]) / float(fp32["throughput_images_per_second"]),
            "packed_vs_original_qat_throughput_ratio": float(row["throughput_images_per_second"]) / float(old_qat["throughput_images_per_second"]),
        })
    if len(pairs) != 240:
        raise RuntimeError(f"Expected 240 matched completed packed-QAT sessions; got {len(pairs)}")
    table = OUT / "records/packed_qat_vs_references.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader(); writer.writerows(pairs)

    def ratio_stats(rows, field):
        values = np.asarray([r[field] for r in rows], dtype=np.float64)
        return tuple(float(x) for x in (np.median(values), np.percentile(values, 25), np.percentile(values, 75)))

    lines = [
        "# E9 QAT inference-export amendment",
        "",
        "## Design",
        "",
        "The original E5 QAT ONNX graphs stored constant weights as FP32 initializers followed by QuantizeLinear/DequantizeLinear nodes. This supplemental, inference-only conversion stores those same quantized weights as signed INT8 initializers and retains the learned scales, zero-points, DequantizeLinear operations, activation graph, and trained parameters. No retraining or recalibration was performed. Original E5 artifacts and E9 results were preserved.",
        "",
        "All 24 converted artifacts matched their source model on a fixed 128-example CIFAR test-input parity check: maximum logit difference was 0 and top-1 agreement was 100%. This was an export-integrity check; no labels were used to select or tune a model.",
        "",
        "The same E9 CPU runner settings were used for 240 sessions (24 artifacts × two thread settings × five rounds). QAT amendment sessions were collected on 2026-12-02, after the original E9 sessions; artifact, thread, and repetition IDs are matched, but the sessions were not interleaved in time. Treat latency comparisons as descriptive because machine background state may have changed between collection dates. The five-round idle gate was passed for every round; above-threshold samples were logged as waits.",
        "",
        "## Paired CPU results",
        "",
        "Latency ratios below 1 indicate lower latency; throughput ratios above 1 indicate higher throughput. Each ratio is computed within dataset, architecture, seed, thread count, and repetition, then summarized across 120 matched records per thread setting.",
        "",
        "| Threads | Comparison | Batch-1 latency ratio, median [Q1, Q3] | Batch-32 throughput ratio, median [Q1, Q3] |",
        "|---:|---|---:|---:|",
    ]
    for threads in (1, 6):
        subset = [r for r in pairs if r["threads"] == threads]
        for label, lat, throughput in (
            ("Packed QAT / FP32", "packed_vs_fp32_latency_ratio", "packed_vs_fp32_throughput_ratio"),
            ("Packed QAT / original QAT export", "packed_vs_original_qat_latency_ratio", "packed_vs_original_qat_throughput_ratio"),
        ):
            lm, lq1, lq3 = ratio_stats(subset, lat)
            tm, tq1, tq3 = ratio_stats(subset, throughput)
            lines.append(f"| {threads} | {label} | {lm:.3f} [{lq1:.3f}, {lq3:.3f}] | {tm:.3f} [{tq1:.3f}, {tq3:.3f}] |")
    unique = {(r["dataset"], r["architecture"], r["seed"]): r for r in pairs}
    old_sizes = [r["original_qat_size_bytes"] for r in unique.values()]
    packed_sizes = [r["packed_qat_size_bytes"] for r in unique.values()]
    fp32_sizes = [r["fp32_size_bytes"] for r in unique.values()]
    lines += [
        "",
        "Median ONNX file sizes across 24 matched model/dataset/seed artifacts were "
        f"{np.median(old_sizes) / 2**20:.2f} MiB for the original QAT export, "
        f"{np.median(packed_sizes) / 2**20:.2f} MiB for packed QAT, and "
        f"{np.median(fp32_sizes) / 2**20:.2f} MiB for FP32. Packing reduced median QAT artifact size by "
        f"{100 * (1 - np.median(np.asarray(packed_sizes) / np.asarray(old_sizes))):.1f}%.",
        "",
        "## Interpretation and scope",
        "",
        "Packing corrected the storage representation but did not improve CPU speed in this rebenchmark. Relative to the original QAT export, packed QAT had higher median batch-1 latency at both thread settings and lower median batch-32 throughput. Its file size was substantially smaller. This is an observation about this QAT conversion, ONNX Runtime CPU execution, and Intel Core i5-9500 setup; it does not establish that QAT is generally slower. The original E9 pooled QAT rows describe the uncompressed export and should not be used as the final QAT file-size result.",
        "",
        "The PTQ references use signed INT8 weights with `reduce_range=True` (the recorded ONNX Runtime 1.30.0 qrange is [-64, 64]); QAT weights were configured for [-128, 127]. Both use one-byte INT8 storage. Therefore, PTQ-versus-QAT speed/size comparisons also differ in weight quantization range and are not a pure comparison of training methods.",
        "",
        "This amendment is supplemental to the original frozen E9 and E10 records. The original E10 Pareto analysis uses the original QAT artifact sizes and timings; use this report and `records/packed_qat_vs_references.csv` for corrected QAT CPU size/performance comparisons. Accuracy analyses are unchanged because the packed graph preserved logits exactly in the parity check.",
        "",
        "Raw sessions, 24,000 latency samples, conversion details, protocol, and completion hashes remain alongside this report.",
        "",
    ]
    report = OUT / "report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    manifest = {"source_protocol_signature": json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))["signature"],
                "paired_sessions": len(pairs),
                "files": [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)}
                          for p in (table, report, OUT / "conversion_report.json", OUT / "records/session_results.csv",
                                    OUT / "records/latency_samples.csv")],
                "updated_at": json.loads((OUT / "state.json").read_text(encoding="utf-8"))["updated_at"]}
    (OUT / "report_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
