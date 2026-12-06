"""Fashion-MNIST loading utilities.

The default experiment mirrors the notebook: the first 10,000 training
examples are split into 8,000 train and 2,000 validation examples.
"""
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

DEFAULT_ROOT = Path("data")
CLASS_NAMES = (
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)

def get_dataloaders(
    data_dir=DEFAULT_ROOT,
    batch_size=128,
    subset_size=10_000,
    train_size=8_000,
    seed=42,
    num_workers=0,
    download=True,
):
    """Return train, validation, test loaders and their datasets."""
    if train_size <= 0 or subset_size <= train_size:
        raise ValueError("Require 0 < train_size < subset_size.")
    if subset_size > 60_000:
        raise ValueError("Fashion-MNIST training set contains 60,000 items.")

    transform = transforms.ToTensor()
    train_data = datasets.FashionMNIST(
        root=str(data_dir), train=True, download=download, transform=transform
    )
    test_data = datasets.FashionMNIST(
        root=str(data_dir), train=False, download=download, transform=transform
    )
    subset = Subset(train_data, range(subset_size))
    train_set, val_set = random_split(
        subset, [train_size, subset_size - train_size],
        generator=torch.Generator().manual_seed(seed),
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_data, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    # Deterministic order for aligned feature/label extraction.
    train_eval_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "train_eval_loader": train_eval_loader,
        "train_dataset": train_set,
        "val_dataset": val_set,
        "test_dataset": test_data,
        "class_names": train_data.classes,
    }

if __name__ == "__main__":
    loaders = get_dataloaders()
    images, labels = next(iter(loaders["train_loader"]))
    print("Images:", tuple(images.shape))
    print("Labels:", tuple(labels.shape))
    print("Pixel range:", images.min().item(), images.max().item())
    print("Classes:", loaders["class_names"])
