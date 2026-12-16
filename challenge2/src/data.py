"""CIFAR-10 development splits and checkpoint-aware image transforms."""

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets


class TwoClassSubset(Dataset):
    def __init__(self, dataset, indices, classes):
        self.dataset = dataset
        self.indices = np.asarray(indices)
        self.label_map = {int(label): i for i, label in enumerate(classes)}

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, label = self.dataset[int(self.indices[index])]
        return image, self.label_map[int(label)]


def split_indices(targets, seed):
    rng = np.random.RandomState(seed)
    classes = rng.permutation(10)[:2]
    targets = np.asarray(targets)
    train_ids, val_ids = [], []
    for label in classes:
        ids = rng.permutation(np.flatnonzero(targets == label))
        train_ids.extend(ids[:50])
        val_ids.extend(ids[50:400])
    return classes, np.array(train_ids), np.array(val_ids)


def create_transforms(model_name, augment=False):
    """Return train and validation transforms for a timm model checkpoint."""
    config_model = timm.create_model(
        model_name, pretrained=False, num_classes=2
    )
    data_config = timm.data.resolve_model_data_config(config_model)
    val_transform = timm.data.create_transform(
        **data_config, is_training=False
    )
    train_transform = (
        timm.data.create_transform(**data_config, is_training=True)
        if augment
        else val_transform
    )
    del config_model
    return train_transform, val_transform


def create_datasets(root, train_transform, val_transform, download=True):
    """Load two transformed views of the CIFAR-10 training partition."""
    train_data = datasets.CIFAR10(
        root=root,
        train=True,
        transform=train_transform,
        download=download,
    )
    val_data = datasets.CIFAR10(
        root=root,
        train=True,
        transform=val_transform,
        download=download,
    )
    return train_data, val_data


def make_loaders(train_data, val_data, seed, batch_size):
    classes, train_ids, val_ids = split_indices(train_data.targets, seed)
    assert not set(train_ids).intersection(val_ids)
    train_subset = TwoClassSubset(train_data, train_ids, classes)
    val_subset = TwoClassSubset(val_data, val_ids, classes)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
    )
    return classes, train_loader, val_loader


def make_fixed_loaders(
    train_data,
    test_data,
    classes,
    train_ids,
    test_ids,
    seed,
    batch_size,
):
    """Create official fixed-split loaders for final evaluation."""
    train_ids = np.asarray(train_ids, dtype=np.int64)
    test_ids = np.asarray(test_ids, dtype=np.int64)
    if len(set(map(int, classes))) != 2:
        raise ValueError("A final split must select exactly two classes")
    train_subset = TwoClassSubset(train_data, train_ids, classes)
    test_subset = TwoClassSubset(test_data, test_ids, classes)
    if len(train_subset) != 100:
        raise RuntimeError("Each final split must contain exactly 100 training images")
    if len(test_subset) != 2000:
        raise RuntimeError("Each final split must contain exactly 2000 test images")
    train_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator,
    )
    test_loader = DataLoader(
        test_subset,
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, test_loader
