"""Training, evaluation, reproducibility, and timing helpers."""

import random
import time

import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync_time(device):
    """Synchronize the selected accelerator and return a wall-clock timestamp."""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    return time.perf_counter()


def _classifier(model):
    if hasattr(model, "head"):
        return model.head
    return model.get_classifier()


def train_one_epoch(model, loader, optimizer, device, frozen_backbone=False):
    if frozen_backbone:
        model.eval()
        _classifier(model).train()
    else:
        model.train()

    total_loss = 0.0
    sample_count = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        sample_count += labels.size(0)
    if sample_count == 0:
        raise ValueError("Cannot train on an empty data loader")
    return total_loss / sample_count


@torch.inference_mode()
def evaluate_loader(model, loader, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    sample_count = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        total_loss += F.cross_entropy(
            logits, labels, reduction="sum"
        ).item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        sample_count += labels.size(0)
    if sample_count == 0:
        raise ValueError("Cannot evaluate an empty data loader")
    return {
        "loss": total_loss / sample_count,
        "accuracy_pct": 100.0 * correct / sample_count,
    }
