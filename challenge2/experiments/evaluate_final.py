"""Evaluate Challenge 2 on fixed instructor/final CIFAR-10 splits.

This script only performs training on the supplied 100-image training subset
and evaluation on the supplied official-test subset. It does not use test
results to tune checkpoints, methods, or hyperparameters.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets

from src.models import (
    CONVNEXT_MODEL_NAME,
    VIT_MODEL_NAME,
    convnext_linear_probe,
    vit_linear_probe,
    vit_partial_ft,
)
from src.data import create_transforms, make_fixed_loaders
from src.train_eval import evaluate_loader, set_seed, sync_time, train_one_epoch
from .run_experiments import create_optimizer, select_device


METHODS = {
    "vit_linear_probe": (vit_linear_probe, VIT_MODEL_NAME, True),
    "vit_partial_ft": (vit_partial_ft, VIT_MODEL_NAME, False),
    "convnext_linear_probe": (
        convnext_linear_probe,
        CONVNEXT_MODEL_NAME,
        True,
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=METHODS,
        default="vit_partial_ft",
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("../provided/final_splits.npz"),
    )
    parser.add_argument(
        "--instances",
        nargs="+",
        type=int,
        default=list(range(1, 51)),
        help="One-based instance numbers from the supplied split file.",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/c2_final_evaluation.json"),
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be at least 1")
    if args.lr_head <= 0 or args.lr_backbone <= 0:
        parser.error("Learning rates must be positive")
    if not args.instances:
        parser.error("Provide at least one instance")
    return args


def load_fixed_splits(path):
    with np.load(path, allow_pickle=False) as data:
        required = {"train_indices", "test_indices", "classes", "seeds"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(
                "Final split file is missing: " + ", ".join(sorted(missing))
            )
        return {
            "train_indices": data["train_indices"].copy(),
            "test_indices": data["test_indices"].copy(),
            "classes": data["classes"].copy(),
            "seeds": data["seeds"].copy(),
        }


def run(args):
    splits = load_fixed_splits(args.splits)
    if splits["train_indices"].shape != (50, 100):
        raise RuntimeError("Expected 50 final splits with 100 training indices")
    if splits["test_indices"].shape != (50, 2000):
        raise RuntimeError("Expected 50 final splits with 2000 test indices")

    for instance in args.instances:
        if not 1 <= instance <= 50:
            raise ValueError("Final instance numbers must be from 1 through 50")

    device = select_device(args.device)
    model_factory, model_name, frozen_backbone = METHODS[args.method]
    train_transform, test_transform = create_transforms(
        model_name, augment=args.augment
    )
    train_data = datasets.CIFAR10(
        root=args.data,
        train=True,
        transform=train_transform,
        download=True,
    )
    test_data = datasets.CIFAR10(
        root=args.data,
        train=False,
        transform=test_transform,
        download=True,
    )

    results = []
    print(
        "Fixed final evaluation: test images are never used for training "
        "or hyperparameter selection."
    )
    print(f"Using device: {device}")

    for instance in args.instances:
        index = instance - 1
        classes = splits["classes"][index]
        seed = int(splits["seeds"][index])
        set_seed(seed)
        train_loader, test_loader = make_fixed_loaders(
            train_data,
            test_data,
            classes,
            splits["train_indices"][index],
            splits["test_indices"][index],
            seed,
            args.batch_size,
        )

        setup_start = sync_time(device)
        model = model_factory(pretrained=True).to(device)
        optimizer = create_optimizer(
            model, args.method, args.lr_head, args.lr_backbone
        )
        model_setup_seconds = sync_time(device) - setup_start

        training_start = sync_time(device)
        for epoch in range(args.epochs):
            loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device,
                frozen_backbone=frozen_backbone,
            )
            print(
                f"Instance {instance}/{args.instances[-1]} "
                f"epoch {epoch + 1}/{args.epochs}: "
                f"training loss {loss:.4f}"
            )
        training_seconds = sync_time(device) - training_start

        inference_start = sync_time(device)
        metrics = evaluate_loader(model, test_loader, device)
        inference_seconds = sync_time(device) - inference_start
        row = {
            "method": args.method,
            "instance": instance,
            "seed": seed,
            "classes": [int(value) for value in classes],
            "train_samples": len(train_loader.dataset),
            "test_samples": len(test_loader.dataset),
            "test_loss": metrics["loss"],
            "accuracy_pct": metrics["accuracy_pct"],
            "model_setup_seconds": model_setup_seconds,
            "training_seconds": training_seconds,
            "inference_seconds": inference_seconds,
            "inference_ms_per_image": (
                1000.0 * inference_seconds / len(test_loader.dataset)
            ),
        }
        results.append(row)
        print(
            f"Instance {instance} test loss: {row['test_loss']:.4f}, "
            f"accuracy: {row['accuracy_pct']:.2f}%, "
            f"training: {training_seconds:.2f}s, "
            f"inference: {inference_seconds:.2f}s"
        )
        del optimizer, model

    accuracies = np.array([row["accuracy_pct"] for row in results])
    training_times = np.array([row["training_seconds"] for row in results])
    inference_times = np.array([row["inference_seconds"] for row in results])
    inference_per_image = np.array(
        [row["inference_ms_per_image"] for row in results]
    )

    payload = {
        "config": {
            "method": args.method,
            "splits": str(args.splits),
            "instances": args.instances,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr_head": args.lr_head,
            "lr_backbone": args.lr_backbone,
            "augment": args.augment,
            "device": str(device),
            "test_images_used_for_training": False,
            "test_images_used_for_tuning": False,
        },
        "results": results,
        "summary": {
            "accuracy_pct": {
                "mean": float(np.mean(accuracies)),
                "std": float(np.std(accuracies)),
            },
            "training_seconds": {
                "mean": float(np.mean(training_times)),
                "std": float(np.std(training_times)),
            },
            "inference_seconds": {
                "mean": float(np.mean(inference_times)),
                "std": float(np.std(inference_times)),
            },
            "inference_ms_per_image": {
                "mean": float(np.mean(inference_per_image)),
                "std": float(np.std(inference_per_image)),
            },
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.output)
    print(f"\nWrote final evaluation to {args.output}")
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    run(parse_args())
