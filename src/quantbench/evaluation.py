"""Model evaluation and classification metrics."""
import numpy as np

from .data import prep_np


def top1(logits, labels):
    return float((logits.argmax(1) == labels).mean())


def agreement(first, second):
    return float((first.argmax(1) == second.argmax(1)).mean())


def torch_logits(model, x_uint8, resolution, device, batch_size=100):
    import torch

    model.eval().to(device)
    outputs = []
    with torch.no_grad():
        for start in range(0, len(x_uint8), batch_size):
            batch = torch.from_numpy(
                prep_np(x_uint8[start:start + batch_size], resolution)
            ).to(device)
            outputs.append(model(batch).float().cpu().numpy())
    return np.concatenate(outputs, axis=0)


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


def evaluate(model, loader, device, resolution, num_classes, mean=None, std=None):
    import torch

    from .data import normalize_tensor

    model.eval()
    logits, labels = [], []
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            images = normalize_tensor(images, resolution, mean=mean, std=std)
            logits.append(model(images).float().cpu().numpy())
            labels.append(targets.numpy())
    all_logits = np.concatenate(logits)
    all_labels = np.concatenate(labels)
    return {
        "accuracy": float((all_logits.argmax(axis=1) == all_labels).mean()),
        "macro_f1": macro_f1_from_logits(all_logits, all_labels, num_classes),
    }
