"""Run Challenge 2 transfer-learning experiments across random data splits."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data import create_datasets, create_transforms, make_loaders
from src.models import (
    CONVNEXT_MODEL_NAME,
    VIT_MODEL_NAME,
    convnext_linear_probe,
    vit_linear_probe,
    vit_partial_ft,
)
from src.train_eval import evaluate_loader, set_seed, sync_time, train_one_epoch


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
        "--methods",
        nargs="+",
        choices=METHODS,
        default=list(METHODS),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-backbone", type=float, default=1e-4)
    parser.add_argument("--output", type=Path, default=Path("results/c2_results.json"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--augment", action="store_true")
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional label stored in per-run rows and aggregate summaries.",
    )
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if not args.seeds:
        parser.error("Provide at least one seed")
    if args.lr_head <= 0 or args.lr_backbone <= 0:
        parser.error("Learning rates must be positive")
    return args


def select_device(requested):
    if requested is not None:
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def create_optimizer(model, method, lr_head, lr_backbone):
    if method == "vit_partial_ft":
        head_parameters = list(model.head.parameters())
        head_ids = {id(parameter) for parameter in head_parameters}
        backbone_parameters = [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad and id(parameter) not in head_ids
        ]
        return torch.optim.AdamW(
            [
                {"params": backbone_parameters, "lr": lr_backbone},
                {"params": head_parameters, "lr": lr_head},
            ],
            weight_decay=0.01,
        )
    classifier = (
        model.head
        if hasattr(model, "head")
        else model.get_classifier()
    )
    return torch.optim.AdamW(
        classifier.parameters(), lr=lr_head, weight_decay=0.01
    )


def summarize(results):
    metrics = (
        "accuracy_pct",
        "training_seconds",
        "inference_seconds",
        "inference_ms_per_image",
    )
    summary = {}
    labels = dict.fromkeys(
        row.get("experiment", row["method"]) for row in results
    )
    for label in labels:
        method_results = [
            row
            for row in results
            if row.get("experiment", row["method"]) == label
        ]
        if not method_results:
            continue
        summary[label] = {}
        for metric in metrics:
            values = [row[metric] for row in method_results]
            summary[label][metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }
    return summary


def run(args):
    device = select_device(args.device)
    print(f"Using device: {device}")
    results = []
    transform_cache = {}

    for method in args.methods:
        model_factory, model_name, frozen_backbone = METHODS[method]
        if model_name not in transform_cache:
            transform_cache[model_name] = create_transforms(
                model_name, augment=args.augment
            )
        train_transform, val_transform = transform_cache[model_name]
        train_data, val_data = create_datasets(
            args.data, train_transform, val_transform
        )

        for seed in args.seeds:
            set_seed(seed)
            classes, train_loader, val_loader = make_loaders(
                train_data, val_data, seed, args.batch_size
            )
            if len(train_loader.dataset) != 100:
                raise RuntimeError("Each split must contain exactly 100 training images")
            if len(val_loader.dataset) != 700:
                raise RuntimeError("Each split must contain exactly 700 validation images")
            print(
                f"\n{method} | seed {seed} | classes {classes.tolist()} "
                f"| train {len(train_loader.dataset)} | validation {len(val_loader.dataset)}"
            )

            setup_start = sync_time(device)
            model = model_factory(pretrained=True).to(device)
            optimizer = create_optimizer(
                model, method, args.lr_head, args.lr_backbone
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
                    f"Epoch {epoch + 1}/{args.epochs}: "
                    f"training loss {loss:.4f}"
                )
            training_seconds = sync_time(device) - training_start

            inference_start = sync_time(device)
            metrics = evaluate_loader(model, val_loader, device)
            inference_seconds = sync_time(device) - inference_start
            row = {
                "method": method,
                "experiment": args.run_name or method,
                "seed": int(seed),
                "classes": [int(label) for label in classes],
                "lr_head": args.lr_head,
                "lr_backbone": args.lr_backbone,
                "augment": args.augment,
                "train_samples": len(train_loader.dataset),
                "validation_samples": len(val_loader.dataset),
                "validation_loss": metrics["loss"],
                "accuracy_pct": metrics["accuracy_pct"],
                "model_setup_seconds": model_setup_seconds,
                "training_seconds": training_seconds,
                "inference_seconds": inference_seconds,
                "inference_ms_per_image": (
                    1000.0 * inference_seconds / len(val_loader.dataset)
                ),
            }
            results.append(row)
            print(
                f"Validation loss: {row['validation_loss']:.4f}, "
                f"accuracy: {row['accuracy_pct']:.2f}%, "
                f"training: {training_seconds:.2f}s, "
                f"inference: {inference_seconds:.2f}s"
            )
            del optimizer, model

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {
            "methods": args.methods,
            "seeds": args.seeds,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr_head": args.lr_head,
            "lr_backbone": args.lr_backbone,
            "augment": args.augment,
            "device": str(device),
        },
        "results": results,
        "summary": summarize(results),
    }
    temporary_output = output.with_name(output.name + ".tmp")
    temporary_output.write_text(json.dumps(payload, indent=2) + "\n")
    temporary_output.replace(output)
    print(f"\nWrote results to {output}")
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    run(parse_args())
