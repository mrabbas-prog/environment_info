"""Reproducible FP32 baseline training and checkpoint management."""
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from .baseline_data import load_baseline_data
from .evaluation import evaluate
from .models import build_model
from .training import train_epoch


def write_json(path, payload):
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
    os.replace(temp_path, path)


def is_completed_run(run_dir, dataset_name, model_name, seed, args):
    summary_path = run_dir / "run_summary.json"
    checkpoint_path = run_dir / "best_fp32.pt"
    metrics_path = run_dir / "epoch_metrics.csv"
    if not summary_path.exists():
        return False
    with summary_path.open(encoding="utf-8") as file:
        summary = json.load(file)
    expected = {
        "experiment": "E2",
        "dataset": dataset_name,
        "architecture": model_name,
        "seed": seed,
        "resolution": args.resolution,
        "split_seed": args.split_seed,
        "train_examples": 45000,
        "validation_examples": 5000,
        "test_examples": 10000,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "optimizer": "SGD",
        "learning_rate": args.learning_rate,
        "momentum": 0.9,
        "weight_decay": args.weight_decay,
    }
    if any(summary.get(key) != value for key, value in expected.items()):
        raise RuntimeError(
            f"Existing run at {run_dir} has incompatible or invalid metadata; "
            "preserving it instead of overwriting."
        )
    expected_profile = getattr(args, "profile", "pretrained224")
    if summary.get("profile", "pretrained224") != expected_profile:
        raise RuntimeError(
            f"Existing run at {run_dir} uses a different training profile; "
            "preserving it instead of overwriting."
        )
    if not checkpoint_path.is_file() or not metrics_path.is_file():
        raise RuntimeError(
            f"Existing run at {run_dir} is incomplete; preserving it instead of overwriting."
        )
    required_metrics = ("best_val_accuracy", "test_accuracy", "test_macro_f1")
    if not all(key in summary for key in required_metrics):
        raise RuntimeError(
            f"Existing run at {run_dir} has no complete evaluation metrics; "
            "preserving it instead of overwriting."
        )
    return True


def train_run(args, dataset_name, model_name, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    data = load_baseline_data(args, dataset_name)
    train_loader = data["train"]
    val_loader = data["val"]
    test_loader = data["test"]
    num_classes = data["num_classes"]
    run_dir = Path(args.out_dir) / dataset_name / model_name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best_fp32.pt"
    metrics_path = run_dir / "epoch_metrics.csv"
    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu_only else "cpu"
    )
    cifar_stem = args.profile == "cifar32_scratch"
    model = build_model(
        model_name,
        num_classes,
        pretrained=not cifar_stem,
        cifar_stem=cifar_stem,
    ).to(device)
    mean = data["normalization_mean"]
    std = data["normalization_std"]
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.learning_rate,
        momentum=0.9,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    best_val_accuracy = -1.0
    best_epoch = 0
    history = []
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        train_metrics = train_epoch(
            model, train_loader, optimizer, device, args.resolution,
            mean=mean, std=std,
        )
        scheduler.step()
        val_metrics = evaluate(
            model, val_loader, device, args.resolution, num_classes,
            mean=mean, std=std,
        )
        row = {
            "epoch": epoch,
            "learning_rate": scheduler.get_last_lr()[0],
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "epoch_time_sec": time.perf_counter() - epoch_started,
        }
        history.append(row)
        print(
            f"[{dataset_name} {model_name} seed={seed}] "
            f"epoch={epoch}/{args.epochs} "
            f"train_acc={row['train_accuracy']:.4f} "
            f"val_acc={row['val_accuracy']:.4f} "
            f"val_macro_f1={row['val_macro_f1']:.4f} "
            f"time_s={row['epoch_time_sec']:.1f}",
            flush=True,
        )
        if val_metrics["accuracy"] > best_val_accuracy:
            best_val_accuracy = val_metrics["accuracy"]
            best_epoch = epoch
            torch.save(
                {
                    "model": model_name,
                    "dataset": dataset_name,
                    "seed": seed,
                    "profile": args.profile,
                    "resolution": args.resolution,
                    "normalization_mean": mean,
                    "normalization_std": std,
                    "epoch": epoch,
                    "num_classes": num_classes,
                    "state_dict": {
                        name: tensor.detach().cpu()
                        for name, tensor in model.state_dict().items()
                    },
                },
                checkpoint_path,
            )

    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    training_time = time.perf_counter() - started
    test_started = time.perf_counter()
    test_metrics = evaluate(
        model, test_loader, device, args.resolution, num_classes,
        mean=mean, std=std,
    )
    test_evaluation_time = time.perf_counter() - test_started
    summary = {
        "experiment": "E2",
        "dataset": dataset_name,
        "architecture": model_name,
        "seed": seed,
        "profile": args.profile,
        "input_pipeline": (
            "CIFAR-native 32x32, random initialization, train-split CIFAR normalization"
            if cifar_stem else
            "ImageNet-pretrained, CIFAR resized to 224 and ImageNet normalized"
        ),
        "resolution": args.resolution,
        "split_seed": args.split_seed,
        "train_examples": data["train_examples"],
        "validation_examples": data["validation_examples"],
        "test_examples": data["test_examples"],
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val_accuracy,
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "training_time_sec": training_time,
        "test_evaluation_time_sec": test_evaluation_time,
        "device": str(device),
        "batch_size": args.batch_size,
        "optimizer": "SGD",
        "learning_rate": args.learning_rate,
        "momentum": 0.9,
        "weight_decay": args.weight_decay,
        "normalization_mean": mean,
        "normalization_std": std,
    }
    write_json(run_dir / "run_summary.json", summary)
    print(
        f"Completed {dataset_name}/{model_name}/seed_{seed}: {summary}",
        flush=True,
    )
