"""CIFAR data loading, splitting, and ImageNet preprocessing."""
import numpy as np


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
DATASET_NAMES = ("cifar10", "cifar100")
NUM_CLASSES = {"cifar10": 10, "cifar100": 100}


def load_compat_data(args):
    """Return uint8 train, validation, and stratified calibration arrays."""
    rng = np.random.RandomState(args.seed)
    if args.smoke_test:
        n_total, n_val_pool, n_classes = 1000, 200, 10
        x = rng.randint(0, 256, (n_total, 32, 32, 3), dtype=np.uint8)
        y = rng.randint(0, n_classes, n_total)
    else:
        import torchvision

        dataset = torchvision.datasets.CIFAR10(
            root=args.data_root, train=True, download=True
        )
        x, y = dataset.data, np.array(dataset.targets)
        n_total, n_val_pool, n_classes = len(x), 5000, 10

    permutation = rng.permutation(n_total)
    train_indices = permutation[:n_total - n_val_pool]
    val_indices = permutation[n_total - n_val_pool:][:args.val_n]
    per_class = max(1, args.calib_n // n_classes)
    calib_indices = []
    for class_index in range(n_classes):
        pool = train_indices[y[train_indices] == class_index]
        calib_indices.extend(
            rng.choice(pool, size=min(per_class, len(pool)), replace=False)
        )

    def to_channels_first(images):
        return np.ascontiguousarray(images.transpose(0, 3, 1, 2))

    return {
        "train": (to_channels_first(x[train_indices]), y[train_indices]),
        "val": (to_channels_first(x[val_indices]), y[val_indices]),
        "calib": (
            to_channels_first(x[np.asarray(calib_indices)]),
            y[np.asarray(calib_indices)],
        ),
        "num_classes": n_classes,
    }


def prep_np(x_uint8, resolution):
    """Convert uint8 NHWC-style samples to normalized NCHW float32 batches."""
    import torch
    import torch.nn.functional as F

    tensor = torch.from_numpy(x_uint8).float() / 255.0
    tensor = F.interpolate(
        tensor, size=(resolution, resolution),
        mode="bilinear", align_corners=False,
    )
    tensor = (
        tensor - torch.from_numpy(IMAGENET_MEAN)
    ) / torch.from_numpy(IMAGENET_STD)
    return tensor.numpy().astype(np.float32)


def normalize_tensor(images, resolution, mean=None, std=None):
    """Resize and normalize a batch, defaulting to ImageNet statistics."""
    import torch.nn.functional as F
    import torch

    if mean is None:
        mean = IMAGENET_MEAN
    if std is None:
        std = IMAGENET_STD
    images = F.interpolate(
        images, size=(resolution, resolution),
        mode="bilinear", align_corners=False,
    )
    mean = torch.as_tensor(mean, dtype=images.dtype, device=images.device)
    std = torch.as_tensor(std, dtype=images.dtype, device=images.device)
    return (images - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
