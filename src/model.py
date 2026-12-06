"""Fully connected autoencoder used in the Fashion-MNIST experiments."""
import torch
from torch import nn

class Autoencoder(nn.Module):
    def __init__(self, latent_dim=10):
        super().__init__()
        if latent_dim < 1:
            raise ValueError("latent_dim must be positive.")
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 128),
            nn.ReLU(),
            nn.Linear(128, 784),
            nn.Sigmoid(),
        )

    def encode(self, x):
        """Map [B, 1, 28, 28] or [B, 784] inputs to latent vectors."""
        if x.ndim == 4:
            x = x.flatten(start_dim=1)
        elif x.ndim != 2:
            raise ValueError(f"Expected 2D or 4D input, got shape {tuple(x.shape)}")
        if x.shape[1] != 784:
            raise ValueError(f"Expected 784 input features, got {x.shape[1]}")
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        original_shape = x.shape
        z = self.encode(x)
        reconstruction = self.decode(z)
        return reconstruction.reshape(original_shape[0], 1, 28, 28)

def load_autoencoder(checkpoint_path, device="cpu"):
    """Load a saved checkpoint produced by src.train."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    latent_dim = checkpoint.get("latent_dim", 10)
    model = Autoencoder(latent_dim=latent_dim).to(device)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()
    return model, checkpoint
