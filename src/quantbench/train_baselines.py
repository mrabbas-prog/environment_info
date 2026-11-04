#!/usr/bin/env python3
"""Command-line entry point for E2 FP32 CIFAR baseline training."""
import argparse
from pathlib import Path

from .baseline_training import is_completed_run, train_run
from .data import DATASET_NAMES
from .models import MODEL_NAMES

SEEDS = (42, 123, 2026)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASET_NAMES, default="cifar10")
    parser.add_argument("--model", choices=MODEL_NAMES, default="resnet18")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--all", action="store_true", help="Run all planned E2 combinations.")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument(
        "--profile", choices=("pretrained224", "cifar32_scratch"),
        default="pretrained224",
    )
    parser.add_argument("--out-dir")
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--cpu-only", action="store_true")
    parser.set_defaults(learning_rate=None)
    return parser


def configure_profile(args):
    if args.profile == "cifar32_scratch":
        if args.resolution not in (None, 32):
            raise ValueError("The cifar32_scratch profile requires --resolution 32.")
        args.resolution = 32
        args.epochs = 40 if args.epochs is None else args.epochs
        args.learning_rate = 0.1 if args.learning_rate is None else args.learning_rate
        default_out_dir = "./results/e2_cifar32_scratch"
    else:
        if args.resolution not in (None, 224):
            raise ValueError("The pretrained224 profile requires --resolution 224.")
        args.resolution = 224
        args.epochs = 10 if args.epochs is None else args.epochs
        args.learning_rate = 0.01 if args.learning_rate is None else args.learning_rate
        default_out_dir = "./results/e2"
    args.out_dir = args.out_dir or default_out_dir
    return args


def main():
    args = configure_profile(build_parser().parse_args())
    datasets = DATASET_NAMES if args.all else (args.dataset,)
    models = MODEL_NAMES if args.all else (args.model,)
    seeds = SEEDS if args.all else (args.seed,)
    for dataset_name in datasets:
        for model_name in models:
            for seed in seeds:
                run_dir = (
                    Path(args.out_dir) / dataset_name / model_name / f"seed_{seed}"
                )
                if is_completed_run(
                    run_dir, dataset_name, model_name, seed, args
                ):
                    print(
                        f"[SKIP] Existing complete E2 run: "
                        f"{dataset_name}/{model_name}/seed_{seed}",
                        flush=True,
                    )
                    continue
                if run_dir.exists() and any(run_dir.iterdir()):
                    raise RuntimeError(
                        f"Run directory {run_dir} already contains files but is "
                        "not a verified completed run; refusing to overwrite it."
                    )
                train_run(args, dataset_name, model_name, seed)


if __name__ == "__main__":
    main()
