
# COMP 433 - Final Project
# Challenge 1 - Experimental Framework

import argparse
import csv
import json
import random
import time

from pathlib import Path

import numpy as np
import torch

from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms


# ==================================================
# 1. DATASET
# ==================================================

class TwoClassSubset(Dataset):

    def __init__(self, dataset, indices, classes):
        self.dataset = dataset
        self.indices = indices

        # Convert the original CIFAR-10 labels to 0 and 1
        self.label_map = {
            int(classes[0]): 0,
            int(classes[1]): 1
        }

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original_index = int(self.indices[index])

        image, label = self.dataset[original_index]

        new_label = self.label_map[int(label)]

        return image, new_label


# ==================================================
# 2. RANDOM SEED
# ==================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================================================
# 3. DEVELOPMENT DATA SPLITTING
# ==================================================

def split_indices(targets, seed):

    rng = np.random.RandomState(seed)

    # Randomly select two of the ten CIFAR-10 classes
    classes = rng.permutation(10)[:2]

    train_indices = []
    val_indices = []

    targets = np.asarray(targets)

    for class_id in classes:

        # Find all images belonging to this class
        class_indices = np.flatnonzero(targets == class_id)

        # Randomly shuffle the indices
        class_indices = rng.permutation(class_indices)

        # Select 50 training images
        train_indices.extend(class_indices[:50])

        # Select 350 validation images
        val_indices.extend(class_indices[50:400])

    # Make sure training and validation do not overlap
    assert not set(train_indices).intersection(val_indices)

    return classes, train_indices, val_indices


# ==================================================
# 4. DATA LOADERS
# ==================================================

def make_loaders(
    train_data,
    eval_data,
    classes,
    train_ids,
    eval_ids,
    seed,
    batch_size=32
):

    train_dataset = TwoClassSubset(
        train_data,
        train_ids,
        classes
    )

    eval_dataset = TwoClassSubset(
        eval_data,
        eval_ids,
        classes
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator
    )

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, eval_loader



# ==================================================
# 6. MODEL TRAINING
# ==================================================

def fit(model, loader, device, epochs, lr, weight_decay):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    loss_function = nn.CrossEntropyLoss()

    model.train()

    for epoch in range(epochs):

        for images, labels in loader:

            # Move data to the CPU or GPU
            images = images.to(device)
            labels = labels.to(device)

            # Clear previous gradients
            optimizer.zero_grad()

            # Forward pass
            predictions = model(images)

            # Calculate loss
            loss = loss_function(predictions, labels)

            # Backward pass
            loss.backward()

            # Update model weights
            optimizer.step()


# ==================================================
# 7. MODEL EVALUATION
# ==================================================

@torch.inference_mode()
def evaluate(model, loader, device):

    model.eval()

    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(images)

        # Select the class with the highest score
        predictions = outputs.argmax(dim=1)

        # Count correct predictions
        correct += (predictions == labels).sum().item()

        total += labels.size(0)

    accuracy = (correct / total) * 100

    return accuracy


# ==================================================
# 8. GPU SYNCHRONIZATION
# ==================================================

def sync(device):

    # Wait for GPU operations to finish before
    # measuring execution time.

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    elif device.type == "mps":
        torch.mps.synchronize()


# ==================================================
# 9. LOAD EXPERIMENTAL SPLITS
# ==================================================

def load_tasks(args, train_data):

    tasks = []

    if args.stage == "final":

        # Load the professor's 50 official splits
        with np.load(args.splits, allow_pickle=False) as data:

            seeds = data["seeds"]
            classes = data["classes"]
            train_indices = data["train_indices"]
            test_indices = data["test_indices"]

            for i in range(len(seeds)):

                task = (
                    int(seeds[i]),
                    classes[i],
                    train_indices[i],
                    test_indices[i]
                )

                tasks.append(task)

        assert len(tasks) == 50

    else:

        # Generate random development splits
        for seed in range(args.dev_runs):

            classes, train_indices, val_indices = split_indices(
                train_data.targets,
                seed
            )

            task = (
                seed,
                classes,
                train_indices,
                val_indices
            )

            tasks.append(task)

    return tasks


# ==================================================
# 10. SAVE RESULTS SUMMARY
# ==================================================

def save_summary(results, output_path):

    metrics = [
        "accuracy_pct",
        "train_seconds",
        "inference_seconds",
        "inference_ms_per_image"
    ]

    summary = {}

    for metric in metrics:

        values = []

        for result in results:
            values.append(result[metric])

        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values))
        }

    summary_path = output_path.with_suffix(".summary.json")

    with open(summary_path, "w") as file:
        json.dump(summary, file, indent=4)

    print("\nExperiment Summary:")
    print(json.dumps(summary, indent=4))


# ==================================================
# 11. MAIN EXPERIMENT
# ==================================================

def run(args, model_factory):

    # Select the device
    if args.device is not None:
        device = torch.device(args.device)

    elif torch.cuda.is_available():
        device = torch.device("cuda")

    else:
        device = torch.device("cpu")

    print("Using device:", device)

    # Convert images to tensors and normalize to [-1, 1]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5)
        )
    ])

    # Load the CIFAR-10 training dataset
    train_data = datasets.CIFAR10(
        root=args.data,
        train=True,
        transform=transform,
        download=True
    )

    # Select the appropriate evaluation dataset
    if args.stage == "final":

        eval_data = datasets.CIFAR10(
            root=args.data,
            train=False,
            transform=transform,
            download=True
        )

    else:
        eval_data = train_data

    # Generate or load the experimental splits
    tasks = load_tasks(args, train_data)

    # Create the results directory
    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    # Open the CSV file without overwriting existing results
    with open(output_path, "x", newline="") as file:

        for instance, task in enumerate(tasks, start=1):

            seed, classes, train_indices, eval_indices = task

            print("\nInstance:", instance, "/", len(tasks))
            print("Classes:", classes)

            # Verify dataset sizes
            assert len(train_indices) == 100

            if args.stage == "final":
                assert len(eval_indices) == 2000
            else:
                assert len(eval_indices) == 700

            set_seed(seed)

            # Prepare the data loaders
            train_loader, eval_loader = make_loaders(
                train_data,
                eval_data,
                classes,
                train_indices,
                eval_indices,
                seed,
                args.batch_size
            )

            # ------------------------------------------
            # Training
            # ------------------------------------------

            sync(device)
            start_time = time.perf_counter()

            # Create a fresh model for every instance
            model = model_factory()
            model = model.to(device)

            fit(
                model,
                train_loader,
                device,
                args.epochs,
                args.lr,
                args.weight_decay
            )

            sync(device)
            training_time = time.perf_counter() - start_time

            # ------------------------------------------
            # Evaluation
            # ------------------------------------------

            start_time = time.perf_counter()

            accuracy = evaluate(
                model,
                eval_loader,
                device
            )

            sync(device)
            inference_time = time.perf_counter() - start_time

            inference_ms_per_image = (
                inference_time * 1000 / len(eval_indices)
            )

            # ------------------------------------------
            # Record results
            # ------------------------------------------

            result = {
                "stage": args.stage,
                "method": args.method,
                "instance": instance,
                "seed": seed,
                "classes": str([int(classes[0]), int(classes[1])]),
                "accuracy_pct": accuracy,
                "train_seconds": training_time,
                "inference_seconds": inference_time,
                "inference_ms_per_image": inference_ms_per_image,
                "epochs": args.epochs,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "batch_size": args.batch_size,
                "device": str(device)
            }

            # Write the CSV header for the first instance
            if instance == 1:

                writer = csv.DictWriter(
                    file,
                    fieldnames=result.keys()
                )

                writer.writeheader()

            writer.writerow(result)
            file.flush()

            results.append(result)

            print(f"Accuracy: {accuracy:.2f}%")
            print(f"Training time: {training_time:.2f}s")
            print(f"Inference time: {inference_time:.2f}s")

    # Calculate the mean and standard deviation
    save_summary(results, output_path)


# ==================================================
# 12. EXPERIMENT CONFIGURATION
# ==================================================

def parser():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=["dev", "final"],
        default="dev"
    )

    parser.add_argument("--dev-runs", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--weight-decay", type=float, default=0.01)

    parser.add_argument("--data", default="./data")
    parser.add_argument("--splits", default="final_splits.npz")
    parser.add_argument("--device", default=None)
    parser.add_argument("--method", default="vit")
    parser.add_argument("--output", default="results/vit_dev.csv")

    return parser

