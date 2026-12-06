import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.extract_features import extract_features
from src.model import Autoencoder, load_autoencoder
from src.train import seed_training, train_autoencoder


class AutoencoderTests(unittest.TestCase):
    def test_encoder_and_reconstruction_shapes(self):
        model = Autoencoder(latent_dim=5)
        images = torch.rand(3, 1, 28, 28)

        latent = model.encode(images)
        reconstruction = model(images)

        self.assertEqual(tuple(latent.shape), (3, 5))
        self.assertEqual(tuple(reconstruction.shape), tuple(images.shape))
        self.assertTrue(torch.all((reconstruction >= 0) & (reconstruction <= 1)))

    def test_flat_inputs_and_invalid_shapes(self):
        model = Autoencoder(latent_dim=2)
        self.assertEqual(tuple(model.encode(torch.rand(2, 784)).shape), (2, 2))
        with self.assertRaises(ValueError):
            model.encode(torch.rand(2, 1, 28))
        with self.assertRaises(ValueError):
            model.encode(torch.rand(2, 100))
        with self.assertRaises(ValueError):
            Autoencoder(latent_dim=0)

    def test_seed_reproduces_model_initialization(self):
        seed_training(23)
        first = Autoencoder(latent_dim=3).state_dict()
        seed_training(23)
        second = Autoencoder(latent_dim=3).state_dict()

        for name in first:
            self.assertTrue(torch.equal(first[name], second[name]), name)

    def test_training_saves_loadable_best_checkpoint(self):
        images = torch.rand(4, 1, 28, 28)
        labels = torch.zeros(4, dtype=torch.long)
        loader = DataLoader(TensorDataset(images, labels), batch_size=2)
        model = Autoencoder(latent_dim=2)

        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "model.pth"
            _, history = train_autoencoder(
                model,
                loader,
                loader,
                epochs=1,
                device="cpu",
                checkpoint_path=checkpoint_path,
                seed=23,
            )
            loaded, checkpoint = load_autoencoder(checkpoint_path)

        self.assertEqual(len(history["train_loss"]), 1)
        self.assertEqual(len(history["val_loss"]), 1)
        self.assertEqual(checkpoint["seed"], 23)
        self.assertEqual(loaded.latent_dim, 2)
        self.assertFalse(loaded.training)

    def test_feature_extraction_keeps_images_and_labels_aligned(self):
        images = torch.rand(5, 1, 28, 28)
        labels = torch.arange(5)
        loader = DataLoader(TensorDataset(images, labels), batch_size=2)

        latent, raw, extracted_labels = extract_features(
            Autoencoder(latent_dim=4),
            loader,
            device="cpu",
        )

        self.assertEqual(latent.shape, (5, 4))
        self.assertEqual(raw.shape, (5, 784))
        self.assertTrue(torch.equal(torch.from_numpy(extracted_labels), labels))


if __name__ == "__main__":
    unittest.main()
