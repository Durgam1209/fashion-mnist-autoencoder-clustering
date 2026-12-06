"""Extract aligned latent vectors, raw pixels, and labels."""
import argparse
from pathlib import Path
import numpy as np
import torch
from .dataset import get_dataloaders
from .model import load_autoencoder

def extract_features(model, loader, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(device).eval()
    latent_batches, raw_batches, label_batches = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            latent = model.encode(images)
            latent_batches.append(latent.cpu().numpy())
            raw_batches.append(images.flatten(start_dim=1).cpu().numpy())
            label_batches.append(labels.numpy())
    return (
        np.concatenate(latent_batches),
        np.concatenate(raw_batches),
        np.concatenate(label_batches),
    )

def main():
    parser = argparse.ArgumentParser(description="Extract autoencoder features.")
    parser.add_argument("--checkpoint", default="models/autoencoder.pth")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--output", default="outputs/features.npz")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    loaders = get_dataloaders(data_dir=args.data_dir, seed=args.seed)
    loader = loaders["train_eval_loader"] if args.split == "train" else loaders["test_loader"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_autoencoder(args.checkpoint, device=device)
    latent, raw, labels = extract_features(model, loader, device=device)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, latent=latent, raw=raw, labels=labels)
    print(f"Saved {len(labels)} samples to {output}")
    print("Latent shape:", latent.shape, "| Raw shape:", raw.shape)

if __name__ == "__main__":
    main()
