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


#dataset

class TwoClassSubset(Dataset):

    def __init__(self, dataset, indices, classes):
        self.dataset = dataset
        self.indices = indices

        #convert CIFAR-10 labels to 0 and 1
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

#random seed
def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


#dev data split
def split_indices(targets, seed):

    rng = np.random.RandomState(seed)

    # select 2/10 CIFAR-10 classes (randomly)
    classes = rng.permutation(10)[:2]

    train_indices = []
    val_indices = []

    targets = np.asarray(targets)

    for class_id in classes:

        #find all images belonging to this class
        class_indices = np.flatnonzero(targets == class_id)

        #randomly shuffle indices
        class_indices = rng.permutation(class_indices)

        #select 50 training images
        train_indices.extend(class_indices[:50])

        #select 350 validation images
        val_indices.extend(class_indices[50:400])

    #make sure training and validation dont overlap
    assert not set(train_indices).intersection(val_indices)

    return classes, train_indices, val_indices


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




#model training
def fit(model, loader, device, epochs, lr, weight_decay,
        val_loader=None, history=None):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    loss_function = nn.CrossEntropyLoss()

    if history is not None:
        train_check = DataLoader(loader.dataset, batch_size=loader.batch_size,
                                 shuffle=False, generator=torch.Generator().manual_seed(0))

    model.train()

    for epoch in range(epochs):

        for images, labels in loader:

            #moving data to gpu or cpu
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad() #zero gradient
            predictions = model(images) #forward pass
            loss = loss_function(predictions, labels) #loss
            loss.backward() #backwards pass
            optimizer.step() #update model weights

        #optional learning curves (dev only)
        if history is not None:
            train_loss, train_accuracy = measure_metrics(model, train_check, device)
            with torch.random.fork_rng(devices=[]):
                val_loss, val_accuracy = measure_metrics(model, val_loader, device)

            history.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy
            })

            model.train() #dropout


#model eval
@torch.inference_mode()
def evaluate(model, loader, device):

    model.eval()

    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        predictions = outputs.argmax(dim=1) #class with highest score
        correct += (predictions == labels).sum().item() #count correct predictions
        total += labels.size(0)

    accuracy = (correct / total) * 100

    return accuracy


@torch.inference_mode()
def measure_metrics(model, loader, device):
    """Calculate average loss and accuracy without updating weights."""
    model.eval()
    loss_function = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)

        total_loss += loss_function(outputs, labels).item()
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, 100 * correct / total


#gpu synchronization
def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


#loading experimental splits
def load_tasks(args, train_data):

    tasks = []

    if args.stage == "final":

        #loading 50 splits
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

        #generating random dev splits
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

#results summary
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

#main experiment
def run(args, model_factory):

    track_history = getattr(args, "track_history", False)
    if track_history and args.stage == "final":
        raise ValueError("History tracking is only allowed during development.")

    if args.device is not None: #selecting device
        device = torch.device(args.device)

    elif torch.cuda.is_available():
        device = torch.device("cuda")

    else:
        device = torch.device("cpu")

    print("Using device:", device)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.5, 0.5, 0.5),
            (0.5, 0.5, 0.5)
        )
    ])

    #loading CIFAR-10 training 
    train_data = datasets.CIFAR10(
        root=args.data,
        train=True,
        transform=transform,
        download=True
    )

    if args.stage == "final":

        eval_data = datasets.CIFAR10(
            root=args.data,
            train=False,
            transform=transform,
            download=True
        )

    else:
        eval_data = datasets.CIFAR10(
            root=args.data,
            train=True,
            transform=transform,
            download=False
        )
    
    if args.augment:
        train_data.transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.5, 0.5, 0.5),
                (0.5, 0.5, 0.5)
            )
    ])

    #generate/load experimental splits
    tasks = load_tasks(args, train_data)

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []
    all_history = []
    history_path = output_path.with_suffix(".history.csv")
    if track_history and history_path.exists():
        raise FileExistsError(history_path)

    #open csv file
    with open(output_path, "x", newline="") as file:

        for instance, task in enumerate(tasks, start=1):

            seed, classes, train_indices, eval_indices = task

            print("\nInstance:", instance, "/", len(tasks))
            print("Classes:", classes)

            #verify dataset sizes
            assert len(train_indices) == 100

            if args.stage == "final":
                assert len(eval_indices) == 2000
            else:
                assert len(eval_indices) == 700

            set_seed(seed)

            train_loader, eval_loader = make_loaders(
                train_data,
                eval_data,
                classes,
                train_indices,
                eval_indices,
                seed,
                args.batch_size
            )

            #training
            sync(device)
            start_time = time.perf_counter()

            # fresh model per instance
            model = model_factory()
            model = model.to(device)

            history = [] if track_history else None

            fit(
                model,
                train_loader,
                device,
                args.epochs,
                args.lr,
                args.weight_decay,
                val_loader=eval_loader if track_history else None,
                history=history
            )

            sync(device)
            training_time = time.perf_counter() - start_time

            if track_history:
                for entry in history:
                    entry["instance"] = instance
                    all_history.append(entry)

            #evaluation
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

            #recording results
            result = {
                "stage": args.stage,
                "track_history": track_history,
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
                "device": str(device),
                "augment": args.augment
            }

            #CSV header for first instance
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

    if track_history:
        with open(history_path, "x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=[
                "instance", "epoch", "train_loss", "train_accuracy",
                "val_loss", "val_accuracy"
            ])
            writer.writeheader()
            writer.writerows(all_history)
        print("Learning curves saved to:", history_path)
        print("Training times include diagnostic evaluation overhead.")

    # Calculate the mean and standard deviation
    save_summary(results, output_path)


#experiment config
def parser():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--stage",
        choices=["dev", "final"],
        default="dev"
    )

    parser.add_argument("--track-history", action="store_true")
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
    parser.add_argument("--augment", action="store_true")

    return parser

