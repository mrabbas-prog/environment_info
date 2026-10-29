#!/usr/bin/env python3
"""Train reproducible FP32 CIFAR baselines for experiments E2 and E8."""
import argparse
import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from .compat_gate import MODEL_NAMES, build_model


DATASET_NAMES = ("cifar10", "cifar100")
SEEDS = (42, 123, 2026)
NUM_CLASSES = {"cifar10": 10, "cifar100": 100}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class CIFARSubset(Dataset):
    def __init__(self, base, indices, training):
        self.base = base
        self.indices = indices
        self.transform = transforms.Compose(
            [transforms.RandomHorizontalFlip(), transforms.ToTensor()]
            if training else [transforms.ToTensor()]
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        source_index = self.indices[index]
        image = self.base.data[source_index]
        label = self.base.targets[source_index]
        from PIL import Image
        return self.transform(Image.fromarray(image)), label


def stratified_split(labels, num_classes, val_per_class, seed):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    train_indices, val_indices = [], []
    for label in range(num_classes):
        class_indices = np.flatnonzero(labels == label)
        if len(class_indices) <= val_per_class:
            raise ValueError(f"Class {label} has too few training examples")
        rng.shuffle(class_indices)
        val_indices.extend(class_indices[:val_per_class])
        train_indices.extend(class_indices[val_per_class:])
    return np.asarray(train_indices), np.asarray(val_indices)


def macro_f1_from_logits(logits, labels, num_classes):
    predictions = logits.argmax(axis=1)
    confusion = np.bincount(
        labels * num_classes + predictions, minlength=num_classes**2
    ).reshape(num_classes, num_classes)
    true_positive = np.diag(confusion)
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    per_class_f1 = np.divide(
        2 * true_positive,
        denominator,
        out=np.zeros(num_classes, dtype=np.float64),
        where=denominator != 0,
    )
    return float(per_class_f1.mean())


def evaluate(model, loader, device, resolution, num_classes):
    model.eval()
    logits, labels = [], []
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            images = F.interpolate(
                images, size=(resolution, resolution),
                mode="bilinear", align_corners=False,
            )
            images = (images - MEAN.to(device)) / STD.to(device)
            logits.append(model(images).float().cpu().numpy())
            labels.append(targets.numpy())
    all_logits = np.concatenate(logits)
    all_labels = np.concatenate(labels)
    return {
        "accuracy": float((all_logits.argmax(axis=1) == all_labels).mean()),
        "macro_f1": macro_f1_from_logits(all_logits, all_labels, num_classes),
    }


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
    if not checkpoint_path.is_file() or not metrics_path.is_file():
        raise RuntimeError(
            f"Existing run at {run_dir} is incomplete; preserving it instead of overwriting."
        )
    if not all(key in summary for key in ("best_val_accuracy", "test_accuracy", "test_macro_f1")):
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

    dataset_type = datasets.CIFAR10 if dataset_name == "cifar10" else datasets.CIFAR100
    train_base = dataset_type(args.data_root, train=True, download=True)
    test_base = dataset_type(args.data_root, train=False, download=True)
    num_classes = NUM_CLASSES[dataset_name]
    val_per_class = len(train_base) // 10 // num_classes
    train_indices, val_indices = stratified_split(
        train_base.targets, num_classes, val_per_class=val_per_class,
        seed=args.split_seed,
    )
    expected_val_size = len(train_base) // 10
    if len(train_indices) != len(train_base) - expected_val_size or len(val_indices) != expected_val_size:
        raise RuntimeError(
            f"Expected a 90/10 train/validation split, got "
            f"{len(train_indices)}/{len(val_indices)}"
        )
    train_ds = CIFARSubset(train_base, train_indices, training=True)
    val_ds = CIFARSubset(train_base, val_indices, training=False)
    test_ds = CIFARSubset(test_base, np.arange(len(test_base)), training=False)

    loader_args = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_args)

    run_dir = Path(args.out_dir) / dataset_name / model_name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best_fp32.pt"
    metrics_path = run_dir / "epoch_metrics.csv"
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu_only else "cpu")
    model = build_model(model_name, num_classes, pretrained=True).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.learning_rate, momentum=0.9,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_val_accuracy = -1.0
    best_epoch = 0
    history = []
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        loss_sum = 0.0
        seen = 0
        correct = 0
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            images = F.interpolate(
                images, size=(args.resolution, args.resolution),
                mode="bilinear", align_corners=False,
            )
            images = (images - MEAN.to(device)) / STD.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(targets)
            seen += len(targets)
            correct += int((logits.argmax(dim=1) == targets).sum().item())

        scheduler.step()
        val_metrics = evaluate(model, val_loader, device, args.resolution, num_classes)
        row = {
            "epoch": epoch,
            "learning_rate": scheduler.get_last_lr()[0],
            "train_loss": loss_sum / seen,
            "train_accuracy": correct / seen,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "epoch_time_sec": time.perf_counter() - epoch_started,
        }
        history.append(row)
        print(
            f"[{dataset_name} {model_name} seed={seed}] "
            f"epoch={epoch}/{args.epochs} train_acc={row['train_accuracy']:.4f} "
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

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    # Test data is evaluated only after model selection is complete.
    training_time = time.perf_counter() - started
    test_started = time.perf_counter()
    test_metrics = evaluate(model, test_loader, device, args.resolution, num_classes)
    test_evaluation_time = time.perf_counter() - test_started
    summary = {
        "experiment": "E2",
        "dataset": dataset_name,
        "architecture": model_name,
        "seed": seed,
        "input_pipeline": "ImageNet-pretrained, CIFAR resized to 224 and ImageNet normalized",
        "resolution": args.resolution,
        "split_seed": args.split_seed,
        "train_examples": len(train_ds),
        "validation_examples": len(val_ds),
        "test_examples": len(test_ds),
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
    }
    write_json(run_dir / "run_summary.json", summary)
    print(f"Completed {dataset_name}/{model_name}/seed_{seed}: {summary}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_NAMES, default="cifar10")
    parser.add_argument("--model", choices=MODEL_NAMES, default="resnet18")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--all", action="store_true", help="Run all planned E2 combinations.")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--out-dir", default="./results/e2")
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()

    datasets_to_run = DATASET_NAMES if args.all else (args.dataset,)
    models_to_run = MODEL_NAMES if args.all else (args.model,)
    seeds_to_run = SEEDS if args.all else (args.seed,)
    for dataset_name in datasets_to_run:
        for model_name in models_to_run:
            for seed in seeds_to_run:
                run_dir = Path(args.out_dir) / dataset_name / model_name / f"seed_{seed}"
                if is_completed_run(run_dir, dataset_name, model_name, seed, args):
                    print(
                        f"[SKIP] Existing complete E2 run: "
                        f"{dataset_name}/{model_name}/seed_{seed}",
                        flush=True,
                    )
                    continue
                if run_dir.exists() and any(run_dir.iterdir()):
                    raise RuntimeError(
                        f"Run directory {run_dir} already contains files but is not "
                        "a verified completed run; refusing to overwrite it."
                    )
                train_run(args, dataset_name, model_name, seed)


if __name__ == "__main__":
    main()
