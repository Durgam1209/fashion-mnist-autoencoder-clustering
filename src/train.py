"""Train the autoencoder and save the best validation checkpoint."""
import argparse
from pathlib import Path
import torch
from torch import nn
from .dataset import get_dataloaders
from .model import Autoencoder

def train_autoencoder(
    model, train_loader, val_loader, epochs=15, learning_rate=1e-3,
    device=None, checkpoint_path="models/autoencoder.pth", seed=None
):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        train_total = 0.0
        train_count = 0
        for images, _ in train_loader:
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstructions = model(images)
            loss = criterion(reconstructions, images)
            loss.backward()
            optimizer.step()
            train_total += loss.item() * images.size(0)
            train_count += images.size(0)
        train_loss = train_total / train_count

        model.eval()
        val_total = 0.0
        val_count = 0
        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(device)
                loss = criterion(model(images), images)
                val_total += loss.item() * images.size(0)
                val_count += images.size(0)
        val_loss = val_total / val_count

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        print(
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"train MSE: {train_loss:.6f} | val MSE: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "latent_dim": model.latent_dim,
                    "best_val_loss": best_val_loss,
                    "epoch": epoch + 1,
                    "seed": seed,
                },
                checkpoint_path,
            )
    print(f"Best checkpoint saved to: {checkpoint_path}")
    return model, history

def seed_training(seed):
    """Seed model initialization and training randomness for repeatable runs."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    parser = argparse.ArgumentParser(description="Train Fashion-MNIST autoencoder.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--latent-dim", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--checkpoint", default="models/autoencoder.pth")
    args = parser.parse_args()

    seed_training(args.seed)
    loaders = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    model = Autoencoder(latent_dim=args.latent_dim)
    train_autoencoder(
        model, loaders["train_loader"], loaders["val_loader"],
        epochs=args.epochs, learning_rate=args.lr,
        checkpoint_path=args.checkpoint,
        seed=args.seed,
    )

if __name__ == "__main__":
    main()
