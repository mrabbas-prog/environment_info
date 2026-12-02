"""Paired statistical analysis for the frozen CIFAR quantization experiments."""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from quantbench.e9_protocol import sha256

ARCHES = ("resnet18", "mobilenet_v2", "shufflenet_v2_x1_0", "efficientnet_b0")
DATASETS = ("cifar10", "cifar100")
SEEDS = (42, 123, 2026)
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 1010


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=5))).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with Path(path).open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def pair_key(dataset, architecture, seed):
    return (dataset, architecture, int(seed))


def scan_inputs(root):
    root = Path(root)
    files = set()
    for exp in ("e4", "e5", "e6", "e7a", "e7b", "e8"):
        for name in ("protocol.json", "state.json", "completion_manifest.json"):
            p = root / "results" / exp / name
            if p.is_file():
                files.add(p)
    e9_manifest = root / "results/e9/benchmark_manifest.json"
    files.add(e9_manifest)
    # Include every result record so exclusions and source status labels remain auditable.
    for exp in ("e4", "e5", "e6", "e7a", "e7b", "e8"):
        for result in (root / "results" / exp / "runs").glob("*/result.json"):
            files.add(result)
    patterns = {
        "e4": ("*/test_predictions.npz",),
        "e5": ("E5-qat-*/paired_test_predictions.npz",),
        "e6": ("*/paired_test_vs_e5.npz",),
        "e7a": ("*/test_predictions.npz",),
        "e7b": ("*/test_predictions.npz",),
        "e8": ("*/test_predictions.npz",),
    }
    for exp, globs in patterns.items():
        for pattern in globs:
            files.update((root / "results" / exp / "runs").glob(pattern))
    for base in (root / "results/e5/runs", root / "results/e5/runs"):
        if base.exists():
            for control in base.glob("E5-control-*/result.json"):
                files.add(control)
    for rel in ("results/e9/records/session_results.csv", "results/e9/summary.md"):
        files.add(root / rel)
    missing = [str(p.relative_to(root)) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError("Required E10 input missing: " + ", ".join(missing[:10]))
    return [{"path": p.relative_to(root).as_posix(), "sha256": sha256(p), "bytes": p.stat().st_size}
            for p in sorted(files)]


def lock_protocol(root, out):
    inputs = scan_inputs(root)
    e7b = read_json(root / "results/e7b/state.json")
    config = {
        "objective": "Paired analysis of all valid preregistered E4-E8 test predictions, E9 CPU trade-offs, and QAT cost; E7b resource failures retained as exclusions.",
        "pairing": "Align by original CIFAR test example ID and require identical labels; analyze each trained checkpoint/configuration separately.",
        "comparisons": ["E4 PTQ vs paired E2 FP32", "E5 QAT vs continued-FP32 control and paired E2 FP32", "E8 FP16 vs paired E2 FP32", "E6 epoch budgets vs paired E5 QAT", "all valid E7a and E7b fixed PTQ settings vs paired E2 FP32", "pairwise calibration methods on the four complete E7b triples"],
        "confidence_interval": {"method": "paired nonparametric bootstrap on per-example correctness difference using its exact {-1,0,+1} empirical distribution", "replicates": BOOTSTRAP_REPLICATES, "seed": BOOTSTRAP_SEED, "interval": "pointwise percentile 95% CI"},
        "hypothesis_test": "two-sided exact McNemar test using exact binomial test on discordant correctness counts",
        "multiple_comparison": "Holm step-down familywise correction across every registered E10 McNemar comparison in the analysis set",
        "metrics": ["test accuracy", "macro-F1", "per-class precision/recall/F1/support", "paired accuracy delta in percentage points", "E9 CPU latency/throughput/model-size/peak-working-set Pareto trade-offs", "QAT train-time and test-accuracy recovery"],
        "e7b_status_at_lock": e7b["counts"],
        "e7b_policy": "Include PASS and DEGRADED conditions with complete predictions; exclude FAIL conditions with no test predictions and list each one with its recorded failure reason.",
        "selection_policy": "No test result is used to select a calibration method, checkpoint, or hyperparameter. E7 sweep results remain report-only and exploratory.",
        "limitations": ["Per-run bootstrap intervals condition on that fixed trained model and test set; they do not capture training-seed uncertainty.", "McNemar p-values are per checkpoint; Holm correction covers the full E10 comparison family.", "E7a/E7b test evaluations are report-only exploratory sweeps; adjusted tests do not undo any exposure from the sweep protocol.", "E9 timing comparisons are CPU-only; E8 GPU timings are excluded."],
    }
    protocol = {"experiment": "E10", "created_at": now(), "status": "locked_before_analysis",
                "config": config, "inputs": inputs}
    protocol["signature"] = digest({"experiment": protocol["experiment"], "config": config, "inputs": inputs})
    target = out / "analysis_protocol.json"
    if target.exists():
        old = read_json(target)
        if old.get("signature") != protocol["signature"]:
            raise RuntimeError("An E10 protocol already exists with a different signature; preserving the existing lock.")
        return old
    out.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    return protocol


def verify_protocol(root, protocol):
    expected = digest({"experiment": protocol["experiment"], "config": protocol["config"], "inputs": protocol["inputs"]})
    if expected != protocol.get("signature"):
        raise RuntimeError("E10 analysis protocol signature is invalid.")
    for item in protocol["inputs"]:
        path = root / item["path"]
        if not path.is_file() or sha256(path) != item["sha256"]:
            raise RuntimeError("Locked E10 input changed: " + item["path"])


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def metrics(labels, predictions, classes):
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    matrix = np.bincount(labels * classes + predictions, minlength=classes * classes).reshape(classes, classes)
    tp = np.diag(matrix).astype(np.float64)
    support = matrix.sum(axis=1).astype(np.int64)
    predicted = matrix.sum(axis=0).astype(np.int64)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp), where=(precision + recall) != 0)
    return {"accuracy": float(tp.sum() / len(labels)), "macro_f1": float(f1.mean()),
            "class_precision": precision, "class_recall": recall, "class_f1": f1,
            "class_support": support, "predictions": predictions}


def model_record(models, model_metrics, per_class, *, model_id, experiment, method, dataset,
                 architecture, seed, run_id, status, config, logits, labels, example_ids,
                 result_accuracy=None, result_macro_f1=None):
    logits = np.asarray(logits)
    labels = np.asarray(labels, dtype=np.int64)
    example_ids = np.asarray(example_ids, dtype=np.int64)
    if logits.ndim != 2 or logits.shape[0] != labels.size or labels.size != example_ids.size:
        raise ValueError("Mismatched prediction dimensions for " + model_id)
    if not np.isfinite(logits).all() or np.unique(example_ids).size != example_ids.size:
        raise ValueError("Nonfinite logits or duplicate test IDs for " + model_id)
    n_classes = logits.shape[1]
    if n_classes != (10 if dataset == "cifar10" else 100):
        raise ValueError("Unexpected class dimension for " + model_id)
    calculated = metrics(labels, logits.argmax(axis=1), n_classes)
    if result_accuracy is not None and abs(float(result_accuracy) - calculated["accuracy"]) > 0.00011:
        raise ValueError("Prediction accuracy differs from recorded result for " + run_id)
    if result_macro_f1 is not None and abs(float(result_macro_f1) - calculated["macro_f1"]) > 0.00001:
        raise ValueError("Prediction macro-F1 differs from recorded result for " + run_id)
    record = {"model_id": model_id, "experiment": experiment, "method": method,
              "dataset": dataset, "architecture": architecture, "seed": int(seed),
              "run_id": run_id, "status": status, "config": config,
              "labels": labels, "example_ids": example_ids,
              "predictions": calculated["predictions"], "accuracy": calculated["accuracy"],
              "macro_f1": calculated["macro_f1"], "classes": n_classes}
    models[model_id] = record
    model_metrics.append({"model_id": model_id, "experiment": experiment, "method": method,
                          "dataset": dataset, "architecture": architecture, "seed": int(seed),
                          "run_id": run_id, "source_status": status, "test_examples": labels.size,
                          "test_accuracy": calculated["accuracy"], "test_macro_f1": calculated["macro_f1"],
                          "config": json.dumps(config, sort_keys=True)})
    for class_id in range(n_classes):
        per_class.append({"model_id": model_id, "experiment": experiment, "method": method,
                          "dataset": dataset, "architecture": architecture, "seed": int(seed),
                          "run_id": run_id, "source_status": status, "class_id": class_id,
                          "support": int(calculated["class_support"][class_id]),
                          "precision": float(calculated["class_precision"][class_id]),
                          "recall": float(calculated["class_recall"][class_id]),
                          "f1": float(calculated["class_f1"][class_id])})
    return record


def _align(reference, candidate):
    ref_ids = reference["example_ids"]
    cand_ids = candidate["example_ids"]
    if ref_ids.size != cand_ids.size or set(ref_ids.tolist()) != set(cand_ids.tolist()):
        raise ValueError("Paired predictions do not contain the same test example IDs: " + candidate["run_id"])
    lookup = {int(example_id): index for index, example_id in enumerate(cand_ids)}
    order = np.fromiter((lookup[int(example_id)] for example_id in ref_ids), dtype=np.int64, count=ref_ids.size)
    labels = candidate["labels"][order]
    if not np.array_equal(reference["labels"], labels):
        raise ValueError("Labels differ for matched example IDs: " + candidate["run_id"])
    return reference["predictions"], candidate["predictions"][order], reference["labels"]


def bootstrap_accuracy_delta(ref_correct, cand_correct, comparison_id):
    difference = cand_correct.astype(np.int8) - ref_correct.astype(np.int8)
    counts = np.bincount(difference + 1, minlength=3).astype(np.float64)
    seed = int.from_bytes(hashlib.sha256(comparison_id.encode()).digest()[:4], "little") ^ BOOTSTRAP_SEED
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(difference.size, counts / difference.size, size=BOOTSTRAP_REPLICATES)
    deltas = (draws[:, 2] - draws[:, 0]) * (100.0 / difference.size)
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def compare(models, comparisons, *, comparison_id, family, reference_id, candidate_id,
            reference_method, candidate_method, source_status, config=None):
    reference, candidate = models[reference_id], models[candidate_id]
    if pair_key(reference["dataset"], reference["architecture"], reference["seed"]) != pair_key(candidate["dataset"], candidate["architecture"], candidate["seed"]):
        raise ValueError("Comparison crosses model/dataset/seed pair: " + comparison_id)
    ref_pred, cand_pred, labels = _align(reference, candidate)
    ref_correct = ref_pred == labels
    cand_correct = cand_pred == labels
    b = int(np.count_nonzero(ref_correct & ~cand_correct))
    c = int(np.count_nonzero(~ref_correct & cand_correct))
    n_discordant = b + c
    p_raw = float(binomtest(min(b, c), n_discordant, 0.5, alternative="two-sided").pvalue) if n_discordant else 1.0
    low, high = bootstrap_accuracy_delta(ref_correct, cand_correct, comparison_id)
    ref_acc = float(ref_correct.mean()); cand_acc = float(cand_correct.mean())
    comparisons.append({"comparison_id": comparison_id, "family": family,
                        "dataset": candidate["dataset"], "architecture": candidate["architecture"],
                        "seed": candidate["seed"], "reference_run_id": reference["run_id"],
                        "candidate_run_id": candidate["run_id"], "reference_method": reference_method,
                        "candidate_method": candidate_method, "source_status": source_status,
                        "test_examples": int(labels.size), "reference_accuracy": ref_acc,
                        "candidate_accuracy": cand_acc,
                        "accuracy_delta_candidate_minus_reference_pp": 100 * (cand_acc - ref_acc),
                        "accuracy_drop_candidate_vs_reference_pp": 100 * (ref_acc - cand_acc),
                        "accuracy_delta_ci95_low_pp": low, "accuracy_delta_ci95_high_pp": high,
                        "reference_macro_f1": reference["macro_f1"], "candidate_macro_f1": candidate["macro_f1"],
                        "macro_f1_delta": candidate["macro_f1"] - reference["macro_f1"],
                        "reference_correct_candidate_wrong": b,
                        "reference_wrong_candidate_correct": c,
                        "mcnemar_exact_p": p_raw, "mcnemar_holm_p": None,
                        "configuration": json.dumps(config or {}, sort_keys=True)})


def holm_adjust(rows):
    order = sorted(range(len(rows)), key=lambda i: float(rows[i]["mcnemar_exact_p"]))
    running = 0.0
    m = len(rows)
    for rank, index in enumerate(order):
        adjusted = min(1.0, (m - rank) * float(rows[index]["mcnemar_exact_p"]))
        running = max(running, adjusted)
        rows[index]["mcnemar_holm_p"] = running


def _check_recorded_test_metrics(result, metric_record, run_id):
    test = result.get("test", {})
    if "accuracy" in test and abs(float(test["accuracy"]) - metric_record["accuracy"]) > 0.00011:
        raise ValueError("Recomputed test accuracy mismatch: " + run_id)
    if "macro_f1" in test and abs(float(test["macro_f1"]) - metric_record["macro_f1"]) > 0.00001:
        raise ValueError("Recomputed test macro-F1 mismatch: " + run_id)


def run_analysis(root, out, protocol):
    root = Path(root).resolve(); out = Path(out)
    models, model_metrics, per_class, comparisons, exclusions = {}, [], [], [], []
    baseline_by_pair, baseline_logits_by_pair, primary_models = {}, {}, {}
    audit = {"prediction_files": [], "counts": {}, "alignment_checks": 0, "fp32_reference_max_abs_diff": 0.0}

    # E4 paired outputs supply the same E2-derived FP32 anchor for the core grid.
    e4_protocol = read_json(root / "results/e4/protocol.json")
    for spec in e4_protocol["runs"]:
        run_id = spec["run_id"]; run_dir = root / "results/e4/runs" / run_id
        result = read_json(run_dir / "result.json"); arrays = load_npz(run_dir / "test_predictions.npz")
        pair = pair_key(spec["dataset"], spec["architecture"], spec["seed"])
        classes = 10 if spec["dataset"] == "cifar10" else 100
        baseline_id = "E2-{}-{}-s{}".format(*pair)
        baseline = model_record(models, model_metrics, per_class, model_id=baseline_id, experiment="E2",
            method="FP32 baseline", dataset=spec["dataset"], architecture=spec["architecture"], seed=spec["seed"],
            run_id="E2-{}-{}-s{}".format(*pair), status="COMPLETE", config={"source":"E4 paired CPU output"},
            logits=arrays["fp32_logits"], labels=arrays["labels"], example_ids=arrays["example_ids"])
        baseline_by_pair[pair] = baseline_id
        baseline_logits_by_pair[pair] = arrays["fp32_logits"].copy()
        ptq_id = run_id + "-PTQ"
        ptq = model_record(models, model_metrics, per_class, model_id=ptq_id, experiment="E4",
            method="PTQ INT8 (E4)", dataset=spec["dataset"], architecture=spec["architecture"], seed=spec["seed"],
            run_id=run_id, status=result["status"], config={"calibration":"MinMax", "size":128, "granularity":"per-channel"},
            logits=arrays["ptq_logits"], labels=arrays["labels"], example_ids=arrays["example_ids"],
            result_accuracy=result.get("test",{}).get("accuracy"), result_macro_f1=result.get("test",{}).get("macro_f1"))
        _check_recorded_test_metrics(result, ptq, run_id)
        primary_models[(pair, "FP32")] = baseline_id; primary_models[(pair, "PTQ")]=ptq_id
        compare(models, comparisons, comparison_id="E4-{}-{}-s{}-PTQ-vs-FP32".format(*pair), family="E4 primary PTQ vs FP32",
                reference_id=baseline_id, candidate_id=ptq_id, reference_method="FP32", candidate_method="PTQ INT8",
                source_status=result["status"], config={"quantization":"E4 frozen MinMax"})
        audit["prediction_files"].append(str((run_dir/"test_predictions.npz").relative_to(root).as_posix()))

    # E5 QAT, its paired continued-FP32 control, and both against the original E2 anchor.
    e5_protocol=read_json(root/"results/e5/protocol.json")
    for spec in [r for r in e5_protocol["runs"] if r.get("condition")=="qat"]:
        run_id=spec["run_id"]; run_dir=root/"results/e5/runs"/run_id
        result=read_json(run_dir/"result.json"); arrays=load_npz(run_dir/"paired_test_predictions.npz")
        pair=pair_key(spec["dataset"],spec["architecture"],spec["seed"]); labels=arrays["labels"]; ids=arrays["example_ids"]
        qat_id=run_id+"-QAT"; control_id=run_id.replace("E5-qat-","E5-control-")+"-FP32"
        qat=model_record(models,model_metrics,per_class,model_id=qat_id,experiment="E5",method="QAT INT8 (E5)",
            dataset=spec["dataset"],architecture=spec["architecture"],seed=spec["seed"],run_id=run_id,status=result["status"],
            config={"epochs":1,"learning_rate":0.0001,"batch_size":16},logits=arrays["qat_logits"],labels=labels,example_ids=ids,
            result_accuracy=result.get("test",{}).get("accuracy"),result_macro_f1=result.get("test",{}).get("macro_f1"))
        control_result=read_json(root/"results/e5/runs"/control_id.replace("-FP32","")/"result.json")
        control=model_record(models,model_metrics,per_class,model_id=control_id,experiment="E5",method="Continued FP32 control (E5)",
            dataset=spec["dataset"],architecture=spec["architecture"],seed=spec["seed"],run_id=control_result["run_id"],status="CONTROL",
            config={"epochs":1,"control":"continued FP32"},logits=arrays["control_logits"],labels=labels,example_ids=ids,
            result_accuracy=control_result.get("test",{}).get("accuracy"),result_macro_f1=control_result.get("test",{}).get("macro_f1"))
        _check_recorded_test_metrics(result,qat,run_id); _check_recorded_test_metrics(control_result,control,control_result["run_id"])
        ref=baseline_by_pair[pair]; primary_models[(pair,"QAT")]=qat_id; primary_models[(pair,"CONTROL")]=control_id
        for candidate_id, ref_id, ref_name, cand_name, suffix in (
            (qat_id,control_id,"continued FP32 control","QAT INT8","QAT-vs-control"),
            (qat_id,ref,"E2 FP32","QAT INT8","QAT-vs-E2-FP32"),
            (control_id,ref,"E2 FP32","continued FP32 control","control-vs-E2-FP32")):
            compare(models,comparisons,comparison_id="{}-{}".format(run_id,suffix),family="E5 paired training comparison",
                    reference_id=ref_id,candidate_id=candidate_id,reference_method=ref_name,candidate_method=cand_name,
                    source_status=result["status"],config={"paired_output":"paired_test_predictions.npz"})
        audit["prediction_files"].append(str((run_dir/"paired_test_predictions.npz").relative_to(root).as_posix()))

    # E8 FP16 paired to the E4 FP32 logits for the identical E2 checkpoint and IDs.
    e8_protocol=read_json(root/"results/e8/protocol.json")
    for spec in e8_protocol["runs"]:
        run_id=spec["run_id"]; run_dir=root/"results/e8/runs"/run_id
        result=read_json(run_dir/"result.json"); arrays=load_npz(run_dir/"test_predictions.npz")
        pair=pair_key(spec["dataset"],spec["architecture"],spec["seed"]); model_id=run_id+"-FP16"
        record=model_record(models,model_metrics,per_class,model_id=model_id,experiment="E8",method="FP16 (E8)",
            dataset=spec["dataset"],architecture=spec["architecture"],seed=spec["seed"],run_id=run_id,status=result["status"],
            config={"precision":"FP16","provider":"CUDAExecutionProvider"},logits=arrays["logits"],labels=arrays["labels"],example_ids=arrays["example_ids"],
            result_accuracy=result.get("test",{}).get("accuracy"),result_macro_f1=result.get("test",{}).get("macro_f1"))
        _check_recorded_test_metrics(result,record,run_id); ref=baseline_by_pair[pair]; primary_models[(pair,"FP16")]=model_id
        compare(models,comparisons,comparison_id=run_id+"-FP16-vs-E2-FP32",family="E8 FP16 vs paired FP32",reference_id=ref,
                candidate_id=model_id,reference_method="E2 FP32",candidate_method="FP16",source_status=result["status"],config={"precision":"FP16"})
        audit["prediction_files"].append(str((run_dir/"test_predictions.npz").relative_to(root).as_posix()))

    # E6 epoch-budget sensitivity has its own paired E5 QAT logits.
    e6_protocol=read_json(root/"results/e6/protocol.json")
    for spec in e6_protocol["runs"]:
        run_id=spec["run_id"]; run_dir=root/"results/e6/runs"/run_id
        result=read_json(run_dir/"result.json"); arrays=load_npz(run_dir/"paired_test_vs_e5.npz")
        pair=pair_key(spec["dataset"],spec["architecture"],spec["seed"]); epochs=int(spec["epoch_budget"])
        e6_id=run_id+"-QAT"; e5_id=primary_models[(pair,"QAT")]
        rec=model_record(models,model_metrics,per_class,model_id=e6_id,experiment="E6",method="QAT {}-epoch budget (E6)".format(epochs),
            dataset=spec["dataset"],architecture=spec["architecture"],seed=spec["seed"],run_id=run_id,status=result["status"],
            config={"epoch_budget":epochs,"selected_epoch":result.get("selected_epoch")},logits=arrays["e6_logits"],labels=arrays["labels"],example_ids=arrays["example_ids"],
            result_accuracy=result.get("test",{}).get("accuracy"),result_macro_f1=result.get("test",{}).get("macro_f1"))
        _check_recorded_test_metrics(result,rec,run_id)
        compare(models,comparisons,comparison_id=run_id+"-vs-E5-QAT",family="E6 QAT epoch sensitivity vs E5 one-epoch QAT",
                reference_id=e5_id,candidate_id=e6_id,reference_method="E5 one-epoch QAT",candidate_method="E6 {}-epoch budget".format(epochs),
                source_status=result["status"],config={"epoch_budget":epochs,"selected_epoch":result.get("selected_epoch")})
        audit["prediction_files"].append(str((run_dir/"paired_test_vs_e5.npz").relative_to(root).as_posix()))

    # E7a full, fixed report-only calibration sweep; all successful outcomes remain included.
    e7a_protocol=read_json(root/"results/e7a/protocol.json")
    for spec in e7a_protocol["runs"]:
        run_id=spec["run_id"]; run_dir=root/"results/e7a/runs"/run_id
        result=read_json(run_dir/"result.json"); arrays=load_npz(run_dir/"test_predictions.npz")
        pair=pair_key(spec["dataset"],spec["architecture"],spec["seed"]); classes=10 if spec["dataset"]=="cifar10" else 100
        base_logits=baseline_logits_by_pair[pair]
        if not np.array_equal(arrays["labels"],models[baseline_by_pair[pair]]["labels"]) or not np.array_equal(arrays["example_ids"],models[baseline_by_pair[pair]]["example_ids"]):
            raise ValueError("E7a test labels/IDs differ from E2: "+run_id)
        maxdiff=float(np.max(np.abs(arrays["fp32_logits"]-base_logits))); audit["fp32_reference_max_abs_diff"]=max(audit["fp32_reference_max_abs_diff"],maxdiff)
        if maxdiff>0.001: raise ValueError("E7a paired FP32 logits materially differ from E4 anchor: "+run_id)
        model_id=run_id+"-PTQ"
        rec=model_record(models,model_metrics,per_class,model_id=model_id,experiment="E7a",method="PTQ E7a",dataset=spec["dataset"],
            architecture=spec["architecture"],seed=spec["seed"],run_id=run_id,status=result["status"],
            config={"calibration_size":spec["calibration_size"],"draw_seed":spec["draw_seed"],"granularity":spec["weight_granularity"],"calibration":"MinMax"},
            logits=arrays["ptq_logits"],labels=arrays["labels"],example_ids=arrays["example_ids"],
            result_accuracy=result.get("test",{}).get("accuracy"),result_macro_f1=result.get("test",{}).get("macro_f1"))
        _check_recorded_test_metrics(result,rec,run_id)
        compare(models,comparisons,comparison_id=run_id+"-PTQ-vs-FP32",family="E7a report-only PTQ sweep vs FP32",
                reference_id=baseline_by_pair[pair],candidate_id=model_id,reference_method="E2 FP32",candidate_method="E7a PTQ",
                source_status=result["status"],config=rec["config"])
        audit["prediction_files"].append(str((run_dir/"test_predictions.npz").relative_to(root).as_posix()))

    # E7b keeps every runnable PASS/DEGRADED setting; the eight memory failures are exclusions.
    e7b_protocol=read_json(root/"results/e7b/protocol.json"); e7b_models_by_pair=defaultdict(dict)
    for spec in e7b_protocol["runs"]:
        run_id=spec["run_id"]; run_dir=root/"results/e7b/runs"/run_id
        result=read_json(run_dir/"result.json"); prediction_path=run_dir/"test_predictions.npz"
        if result.get("status")=="FAIL" or not prediction_path.is_file():
            exclusions.append({"experiment":"E7b","run_id":run_id,"dataset":spec["dataset"],
                "architecture":spec["architecture"],"seed":spec["seed"],"calibration_method":spec.get("calibration_method"),
                "status":result.get("status"),"reason":result.get("error","No test prediction file; resource-limited calibration failure."),
                "treatment":"Excluded from paired accuracy and McNemar analyses; failure is a resource exclusion, not a model-quality result."})
            continue
        arrays=load_npz(prediction_path); pair=pair_key(spec["dataset"],spec["architecture"],spec["seed"])
        if not np.array_equal(arrays["labels"],models[baseline_by_pair[pair]]["labels"]) or not np.array_equal(arrays["example_ids"],models[baseline_by_pair[pair]]["example_ids"]):
            raise ValueError("E7b test labels/IDs differ from E2: "+run_id)
        maxdiff=float(np.max(np.abs(arrays["fp32_logits"]-baseline_logits_by_pair[pair]))); audit["fp32_reference_max_abs_diff"]=max(audit["fp32_reference_max_abs_diff"],maxdiff)
        if maxdiff>0.001: raise ValueError("E7b paired FP32 logits materially differ from E4 anchor: "+run_id)
        model_id=run_id+"-PTQ"
        rec=model_record(models,model_metrics,per_class,model_id=model_id,experiment="E7b",method="PTQ E7b",dataset=spec["dataset"],
            architecture=spec["architecture"],seed=spec["seed"],run_id=run_id,status=result["status"],
            config={"calibration_method":spec["calibration_method"],"calibration_size":spec["calibration_size"],"draw_seed":spec["draw_seed"],"granularity":spec["weight_granularity"]},
            logits=arrays["ptq_logits"],labels=arrays["labels"],example_ids=arrays["example_ids"],
            result_accuracy=result.get("test",{}).get("accuracy"),result_macro_f1=result.get("test",{}).get("macro_f1"))
        _check_recorded_test_metrics(result,rec,run_id)
        e7b_models_by_pair[pair][spec["calibration_method"]]=model_id
        compare(models,comparisons,comparison_id=run_id+"-PTQ-vs-FP32",family="E7b runnable calibration result vs FP32",
                reference_id=baseline_by_pair[pair],candidate_id=model_id,reference_method="E2 FP32",candidate_method="E7b PTQ",
                source_status=result["status"],config=rec["config"])
        audit["prediction_files"].append(str(prediction_path.relative_to(root).as_posix()))
    for pair, by_method in e7b_models_by_pair.items():
        available=[method for method in ("MinMax","Entropy","Percentile") if method in by_method]
        if len(available)==3:
            for i, ref_method in enumerate(available):
                for cand_method in available[i+1:]:
                    compare(models,comparisons,comparison_id="E7b-{}-{}-s{}-{}-vs-{}".format(*pair,ref_method,cand_method),
                        family="E7b matched calibration-method comparison",reference_id=by_method[ref_method],candidate_id=by_method[cand_method],
                        reference_method="E7b "+ref_method,candidate_method="E7b "+cand_method,source_status="matched runnable triple",
                        config={"paired_calibration_methods":available})

    holm_adjust(comparisons)
    out.mkdir(parents=True,exist_ok=True); records_dir=out/"records"; records_dir.mkdir(exist_ok=True)
    write_csv(records_dir/"model_metrics.csv",model_metrics)
    write_csv(records_dir/"per_class_metrics.csv",per_class)
    write_csv(records_dir/"paired_comparisons.csv",comparisons)
    write_csv(records_dir/"e7b_exclusions.csv",exclusions)

    # QAT cost/recovery: E5 matched QAT/control wall time and E6 epoch-budget sensitivity.
    qat_cost=[]
    e5_lookup={pair_key(m["dataset"],m["architecture"],m["seed"]):m for m in models.values() if m["experiment"]=="E5" and m["method"]=="QAT INT8 (E5)"}
    for spec in [r for r in e5_protocol["runs"] if r.get("condition")=="qat"]:
        pair=pair_key(spec["dataset"],spec["architecture"],spec["seed"]); run_id=spec["run_id"]
        qat_result=read_json(root/"results/e5/runs"/run_id/"result.json")
        control_id=run_id.replace("E5-qat-","E5-control-"); control_result=read_json(root/"results/e5/runs"/control_id/"result.json")
        qat_model=e5_lookup[pair]; control_model=models[control_id+"-FP32"]; base=models[baseline_by_pair[pair]]
        qat_cost.append({"experiment":"E5","dataset":spec["dataset"],"architecture":spec["architecture"],"seed":spec["seed"],
            "epoch_budget":1,"selected_epoch":1,"training_seconds":qat_result["training"]["training_time_sec"],
            "continued_fp32_control_seconds":control_result["training"]["training_time_sec"],"extra_training_seconds_vs_qat":control_result["training"]["training_time_sec"]-qat_result["training"]["training_time_sec"],
            "test_accuracy":qat_model["accuracy"],"test_accuracy_delta_vs_e2_pp":100*(qat_model["accuracy"]-base["accuracy"]),
            "continued_fp32_test_accuracy":control_model["accuracy"],"continued_fp32_delta_vs_e2_pp":100*(control_model["accuracy"]-base["accuracy"]),
            "qat_minus_control_accuracy_pp":100*(qat_model["accuracy"]-control_model["accuracy"]),
            "accuracy_recovered_by_control_pp":100*(control_model["accuracy"]-qat_model["accuracy"]),
            "source_status":qat_result["status"]})
    e6_protocol=read_json(root/"results/e6/protocol.json")
    for spec in e6_protocol["runs"]:
        run_id=spec["run_id"]; result=read_json(root/"results/e6/runs"/run_id/"result.json")
        pair=pair_key(spec["dataset"],spec["architecture"],spec["seed"]); method_model=models[run_id+"-QAT"]
        one_epoch=[r for r in e6_protocol["runs"] if pair_key(r["dataset"],r["architecture"],r["seed"])==pair and int(r["epoch_budget"])==1][0]
        one_result=read_json(root/"results/e6/runs"/one_epoch["run_id"]/"result.json")
        one_model=models[one_epoch["run_id"]+"-QAT"]
        train_seconds=float(result["training"]["training_time_sec"]); base_seconds=float(one_result["training"]["training_time_sec"])
        extra=train_seconds-base_seconds; delta=100*(method_model["accuracy"]-one_model["accuracy"])
        qat_cost.append({"experiment":"E6","dataset":spec["dataset"],"architecture":spec["architecture"],"seed":spec["seed"],
            "epoch_budget":int(spec["epoch_budget"]),"selected_epoch":result.get("selected_epoch"),"training_seconds":train_seconds,
            "continued_fp32_control_seconds":None,"extra_training_seconds_vs_qat":extra,"test_accuracy":method_model["accuracy"],
            "test_accuracy_delta_vs_e2_pp":100*(method_model["accuracy"]-models[baseline_by_pair[pair]]["accuracy"]),
            "continued_fp32_test_accuracy":None,"continued_fp32_delta_vs_e2_pp":None,
            "qat_minus_control_accuracy_pp":delta,"accuracy_recovered_by_control_pp":None,
            "accuracy_gain_pp_vs_e6_one_epoch":delta,
            "gain_pp_per_extra_training_min":(delta/(extra/60.0) if extra>0 else None),"source_status":result["status"]})
    write_csv(records_dir/"qat_cost_recovery.csv",qat_cost)

    # Pareto records combine test accuracy with E9 CPU latency, artifact bytes and process memory.
    e9_sessions=read_csv(root/"results/e9/records/session_results.csv")
    latency={}
    for row in e9_sessions:
        if row["status"]!="PASS": continue
        key=(row["artifact_id"],int(row["intra_op_num_threads"]))
        latency.setdefault(key,[]).append(row)
    e9_protocol=read_json(root/"results/e9/protocol.json")
    artifact_index={(a["dataset"],a["architecture"],int(a["seed"]),a["artifact_type"]):a for a in e9_protocol["artifacts"]}
    pareto=[]
    for dataset in DATASETS:
        for architecture in ARCHES:
            for seed in SEEDS:
                pair=pair_key(dataset,architecture,seed)
                available=[]
                for typ,label in (("fp32","FP32"),("ptq_int8","PTQ"),("qat_int8","QAT"),("fp16","FP16")):
                    model_id=primary_models[(pair,label)]; model=models[model_id]
                    artifact=artifact_index[(dataset,architecture,seed,typ)]
                    for threads in (1,6):
                        obs=latency[(artifact["artifact_id"],threads)]
                        available.append({"dataset":dataset,"architecture":architecture,"seed":seed,"method":label,
                            "artifact_id":artifact["artifact_id"],"thread_setting":threads,"test_accuracy":model["accuracy"],
                            "test_macro_f1":model["macro_f1"],"median_batch1_latency_ms":float(np.median([float(x["latency_median_ms"]) for x in obs])),
                            "median_batch1_p95_ms":float(np.median([float(x["latency_p95_ms"]) for x in obs])),
                            "median_batch32_images_per_sec":float(np.median([float(x["throughput_images_per_second"]) for x in obs])),
                            "median_peak_working_set_mib":float(np.median([float(x["peak_working_set_mib"]) for x in obs])),
                            "artifact_size_bytes":artifact["bytes"],"source_status":model["status"]})
                for row in available:
                    row["pareto_optimal_accuracy_latency_size"] = not any(
                        other is not row and other["thread_setting"]==row["thread_setting"] and
                        other["dataset"]==row["dataset"] and other["architecture"]==row["architecture"] and other["seed"]==row["seed"] and
                        other["test_accuracy"]>=row["test_accuracy"] and
                        other["median_batch1_latency_ms"]<=row["median_batch1_latency_ms"] and
                        other["artifact_size_bytes"]<=row["artifact_size_bytes"] and
                        (other["test_accuracy"]>row["test_accuracy"] or other["median_batch1_latency_ms"]<row["median_batch1_latency_ms"] or other["artifact_size_bytes"]<row["artifact_size_bytes"])
                        for other in available)
                    pareto.append(row)
    write_csv(records_dir/"pareto_tradeoffs.csv",pareto)

    audit["counts"]={"models":len(model_metrics),"paired_comparisons":len(comparisons),"per_class_rows":len(per_class),
        "e7b_valid_conditions":sum(x["experiment"]=="E7b" for x in model_metrics),"e7b_exclusions":len(exclusions),
        "e7a_conditions":sum(x["experiment"]=="E7a" for x in model_metrics),"pareto_rows":len(pareto),"qat_cost_rows":len(qat_cost)}
    if audit["counts"]["e7b_exclusions"]!=8 or audit["counts"]["e7b_valid_conditions"]!=16 or audit["counts"]["e7a_conditions"]!=240:
        raise RuntimeError("E7a/E7b inventory differs from the recorded scope; see the E7 state files.")
    audit["comparison_family_counts"]={}
    for row in comparisons: audit["comparison_family_counts"][row["family"]]=audit["comparison_family_counts"].get(row["family"],0)+1
    audit["alignment_checks"] = len(comparisons)
    audit["analysis_protocol_signature"]=protocol["signature"]
    audit["interpretation_note"] = "E10 consolidates already-completed experiments; test metrics had appeared in per-experiment outputs before the combined analysis lock, so the report is a post-hoc synthesis, not a preregistered confirmatory study."
    audit["completed_at"]=now()
    (out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    _write_report(out,models,comparisons,exclusions,qat_cost,audit)
    return audit


def _write_report(out,models,comparisons,exclusions,qat_cost,audit):
    family={}
    for row in comparisons: family.setdefault(row["family"],[]).append(row)
    lines=["# E10 paired analysis", "", "Status: complete.", "",
        "## Data and exclusions", "",
        "E10 recomputed test accuracy, macro-F1, and per-class metrics from the saved logits, labels, and original example IDs. Paired contrasts align by example ID and verify labels before testing. All registered E4/E5/E6/E7a/E7b/E8 inputs were hash-locked; E7a's 240 report-only configurations and all 16 runnable E7b configurations are included. The eight E7b calibration OOM failures have no test predictions and are excluded as resource-limited, not as quality failures.", "",
        "The complete E7b exclusion list is in `records/e7b_exclusions.csv`. Degraded but runnable configurations remain included with their source status attached.", "",
        "## Inference methods", "",
        "Accuracy deltas are candidate minus reference in percentage points. The 95% intervals are pointwise paired bootstrap intervals (10,000 resamples) using the exact empirical distribution of paired correctness differences. Each test uses a two-sided exact McNemar test. Holm step-down adjusted p-values control family-wise error across the full registered comparison family; they are in `records/paired_comparisons.csv`. These per-checkpoint intervals condition on the trained model and do not capture seed uncertainty.", "",
        "## Headline paired results", "",
        "| Comparison family | n comparisons | Mean accuracy delta (pp) | Range (pp) | Holm significant at 0.05 |", "|---|---:|---:|---:|---:|"]
    headline = [
        ("E4 PTQ vs FP32", family.get("E4 primary PTQ vs FP32", [])),
        ("E5 QAT vs continued-FP32 control", [r for r in family.get("E5 paired training comparison", []) if r["candidate_method"] == "QAT INT8" and r["reference_method"] == "continued FP32 control"]),
        ("E5 QAT vs original FP32", [r for r in family.get("E5 paired training comparison", []) if r["candidate_method"] == "QAT INT8" and r["reference_method"] == "E2 FP32"]),
        ("E5 continued-FP32 vs original FP32", [r for r in family.get("E5 paired training comparison", []) if r["candidate_method"] == "continued FP32 control"]),
        ("E8 FP16 vs FP32", family.get("E8 FP16 vs paired FP32", [])),
        ("E6 QAT epoch sensitivity vs E5 QAT", family.get("E6 QAT epoch sensitivity vs E5 one-epoch QAT", [])),
        ("E7a report-only sweep vs FP32", family.get("E7a report-only PTQ sweep vs FP32", [])),
        ("E7b runnable settings vs FP32", family.get("E7b runnable calibration result vs FP32", [])),
        ("E7b matched calibration-method tests", family.get("E7b matched calibration-method comparison", [])),
    ]
    for name, rows in headline:
        if not rows: continue
        deltas=[float(r["accuracy_delta_candidate_minus_reference_pp"]) for r in rows]
        sig=sum(float(r["mcnemar_holm_p"])<0.05 for r in rows)
        lines.append("| {} | {} | {:.3f} | {:.3f} to {:.3f} | {} |".format(name,len(rows),float(np.mean(deltas)),min(deltas),max(deltas),sig))
    e5_rows=[r for r in qat_cost if r["experiment"]=="E5"]
    e6_extra=[r for r in qat_cost if r["experiment"]=="E6" and int(r["epoch_budget"])>1]
    e5_qat_time=float(np.mean([float(r["training_seconds"]) for r in e5_rows]))/60.0
    e5_ctrl_time=float(np.mean([float(r["continued_fp32_control_seconds"]) for r in e5_rows]))/60.0
    e5_delta=float(np.mean([float(r["qat_minus_control_accuracy_pp"]) for r in e5_rows]))
    e6_extra_mean=float(np.mean([float(r["extra_training_seconds_vs_qat"]) for r in e6_extra]))/60.0
    e6_delta_mean=float(np.mean([float(r["accuracy_gain_pp_vs_e6_one_epoch"]) for r in e6_extra]))
    lines += ["", "E7a/E7b results are report-only exploratory sweeps; multiple-comparison correction does not remove any test-set exposure from those fixed sweeps.", "",
        "## QAT cost and recovery", "",
        "Across the 24 E5 pairs, QAT averaged {:.2f} minutes of training versus {:.2f} minutes for its continued-FP32 control, with mean QAT-minus-control test accuracy of {:.2f} pp. E6 budgets longer than one epoch used an average {:.1f} additional minutes and changed test accuracy by a mean {:.2f} pp versus their paired one-epoch E6 run. These are observed training costs and report-only test outcomes, not a causal efficiency estimate. Full per-pair values, including selected epochs and gain per extra minute, are in `records/qat_cost_recovery.csv`. The 10-epoch E6 budget may spend time beyond its validation-selected checkpoint.".format(e5_qat_time,e5_ctrl_time,e5_delta,e6_extra_mean,e6_delta_mean), "",
        "## Accuracy and CPU trade-offs", "",
        "Per-class precision, recall, F1 and support are in `records/per_class_metrics.csv`. The E9 CPU Pareto table is in `records/pareto_tradeoffs.csv`; it combines per-checkpoint test accuracy with CPU batch-1 latency, batch-32 throughput, file size and peak working set. Pareto flags compare only the four matched primary artifacts within each dataset/model/seed/thread group. E8 CUDA latency is not included.", "",
        "E10 consolidates experiments whose individual summaries and test metrics already existed before this combined analysis protocol was locked. Treat the inferential section as a post-hoc synthesis, not a preregistered confirmatory study. No new test outcomes were used to choose settings here. E7a/E7b remain exploratory report-only sweeps. E7b resource failures are explicit exclusions; the separate native-32 scratch ablation is outside the primary pretrained 224x224 comparison and no causal stem conclusion is drawn.", ""]
    (Path(out)/"summary.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root",default=".")
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--status",action="store_true")
    args=parser.parse_args(); root=Path(args.repo_root).resolve(); out=root/"results/e10"
    if args.status:
        state_path=out/"state.json"
        print(json.dumps(read_json(state_path) if state_path.exists() else {"status":"not_started"},indent=2)); return
    if args.prepare:
        protocol=lock_protocol(root,out)
        state={"status":"prepared","analysis_protocol_signature":protocol["signature"],"locked_inputs":len(protocol["inputs"]),"updated_at":now()}
        out.mkdir(parents=True,exist_ok=True); (out/"state.json").write_text(json.dumps(state,indent=2)+"\n",encoding="utf-8")
        print("E10 analysis inputs locked: {} files; signature {}".format(len(protocol["inputs"]),protocol["signature"])); return
    if args.run:
        protocol=read_json(out/"analysis_protocol.json"); verify_protocol(root,protocol)
        state={"status":"running","analysis_protocol_signature":protocol["signature"],"started_at":now()}
        (out/"state.json").write_text(json.dumps(state,indent=2)+"\n",encoding="utf-8")
        audit=run_analysis(root,out,protocol)
        state.update({"status":"complete","completed_at":audit["completed_at"],"analysis_protocol_signature":protocol["signature"],**audit["counts"]})
        (out/"state.json").write_text(json.dumps(state,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(state,indent=2)); return
    parser.print_help()


if __name__=="__main__":
    main()
