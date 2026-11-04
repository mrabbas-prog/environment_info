"""Dataset adapters and deterministic train/validation splits for E2."""
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from .data import IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES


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
        from PIL import Image

        source_index = self.indices[index]
        image = self.base.data[source_index]
        label = self.base.targets[source_index]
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


def load_baseline_data(args, dataset_name):
    dataset_type = (
        datasets.CIFAR10 if dataset_name == "cifar10" else datasets.CIFAR100
    )
    train_base = dataset_type(args.data_root, train=True, download=True)
    test_base = dataset_type(args.data_root, train=False, download=True)
    num_classes = NUM_CLASSES[dataset_name]
    val_per_class = len(train_base) // 10 // num_classes
    train_indices, val_indices = stratified_split(
        train_base.targets, num_classes, val_per_class=val_per_class,
        seed=args.split_seed,
    )
    expected_val_size = len(train_base) // 10
    if (
        len(train_indices) != len(train_base) - expected_val_size
        or len(val_indices) != expected_val_size
    ):
        raise RuntimeError(
            f"Expected a 90/10 train/validation split, got "
            f"{len(train_indices)}/{len(val_indices)}"
        )

    if args.profile == "cifar32_scratch":
        train_pixels = (
            train_base.data[train_indices].astype(np.float32) / 255.0
        )
        mean = train_pixels.mean(axis=(0, 1, 2))
        std = train_pixels.std(axis=(0, 1, 2))
    else:
        mean = IMAGENET_MEAN.reshape(3)
        std = IMAGENET_STD.reshape(3)

    loader_args = {
        "batch_size": args.batch_size,
        "num_workers": args.workers,
        "pin_memory": torch.cuda.is_available(),
    }
    return {
        "train": DataLoader(
            CIFARSubset(train_base, train_indices, training=True),
            shuffle=True,
            **loader_args,
        ),
        "val": DataLoader(
            CIFARSubset(train_base, val_indices, training=False),
            shuffle=False,
            **loader_args,
        ),
        "test": DataLoader(
            CIFARSubset(test_base, np.arange(len(test_base)), training=False),
            shuffle=False,
            **loader_args,
        ),
        "num_classes": num_classes,
        "train_examples": len(train_indices),
        "validation_examples": len(val_indices),
        "test_examples": len(test_base),
        "normalization_mean": mean.tolist(),
        "normalization_std": std.tolist(),
    }
