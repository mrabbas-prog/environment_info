"""Training-step helpers used by the compatibility gate and E2 runner."""
import numpy as np

from .data import normalize_tensor, prep_np


def train_steps(model, train, resolution, steps, learning_rate, device, batch_size):
    import torch
    import torch.nn.functional as F

    x, y = train
    model.train().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=learning_rate, momentum=0.9
    )
    rng = np.random.RandomState(0)
    for _ in range(steps):
        indices = rng.choice(
            len(x), size=min(batch_size, len(x)), replace=False
        )
        images = x[indices].copy()
        flip = rng.rand(len(indices)) < 0.5
        images[flip] = images[flip][..., ::-1]
        inputs = torch.from_numpy(
            prep_np(np.ascontiguousarray(images), resolution)
        ).to(device)
        targets = torch.from_numpy(y[indices]).long().to(device)
        optimizer.zero_grad()
        F.cross_entropy(model(inputs), targets).backward()
        optimizer.step()
    return model


def train_epoch(model, loader, optimizer, device, resolution, mean=None, std=None):
    import torch.nn.functional as F

    model.train()
    loss_sum = 0.0
    seen = 0
    correct = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        images = normalize_tensor(images, resolution, mean=mean, std=std)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        optimizer.step()
        loss_sum += float(loss.item()) * len(targets)
        seen += len(targets)
        correct += int((logits.argmax(dim=1) == targets).sum().item())
    return {"loss": loss_sum / seen, "accuracy": correct / seen}
