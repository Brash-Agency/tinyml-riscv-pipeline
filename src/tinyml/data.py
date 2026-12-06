"""CIFAR-10 loaders.

Inputs are scaled to [0, 1] with no mean/std normalization. This keeps the
deployed preprocessing trivial (uint8 pixel / 255 -> int8 via the input
quantization params), so training and firmware cannot silently disagree.
"""
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")


def get_datasets(data_dir: str | Path, download: bool = False):
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),  # uint8 HWC -> float CHW in [0, 1]
    ])
    test_tf = transforms.ToTensor()
    root = str(data_dir)
    train = datasets.CIFAR10(root, train=True, transform=train_tf, download=download)
    test = datasets.CIFAR10(root, train=False, transform=test_tf, download=download)
    return train, test


def get_loaders(data_dir, batch_size: int, num_workers: int, download: bool = False):
    train, test = get_datasets(data_dir, download)
    common = dict(num_workers=num_workers, persistent_workers=num_workers > 0)
    train_dl = DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=True, **common)
    test_dl = DataLoader(test, batch_size=512, shuffle=False, **common)
    return train_dl, test_dl


@torch.no_grad()
def evaluate(model, loader, device="cpu", num_classes: int = 10):
    """Return (top1_accuracy, confusion_matrix[true, pred])."""
    model.eval()
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        cm += torch.bincount(y * num_classes + pred, minlength=num_classes ** 2).view(num_classes, num_classes)
    acc = cm.diag().sum().item() / cm.sum().item()
    return acc, cm
