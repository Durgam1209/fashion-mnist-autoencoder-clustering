import unittest
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from src.dataset import get_dataloaders


class DatasetTests(unittest.TestCase):
    @staticmethod
    def fake_dataset(root, train, download, transform):
        size = 12 if train else 5
        images = torch.arange(size * 28 * 28, dtype=torch.float32).reshape(size, 1, 28, 28)
        labels = torch.arange(size) % 10
        dataset = TensorDataset(images, labels)
        dataset.classes = [str(index) for index in range(10)]
        return dataset

    @patch("src.dataset.datasets.FashionMNIST", side_effect=fake_dataset)
    def test_seed_reproduces_split_and_training_batch_order(self, _fashion_mnist):
        first = get_dataloaders(
            subset_size=10,
            train_size=8,
            batch_size=4,
            seed=17,
            download=False,
        )
        second = get_dataloaders(
            subset_size=10,
            train_size=8,
            batch_size=4,
            seed=17,
            download=False,
        )

        self.assertEqual(first["train_dataset"].indices, second["train_dataset"].indices)
        self.assertEqual(first["val_dataset"].indices, second["val_dataset"].indices)
        self.assertTrue(
            set(first["train_dataset"].indices).isdisjoint(first["val_dataset"].indices)
        )
        first_order = torch.cat([labels for _, labels in first["train_loader"]])
        second_order = torch.cat([labels for _, labels in second["train_loader"]])
        self.assertTrue(torch.equal(first_order, second_order))
        self.assertEqual(len(first["test_dataset"]), 5)

    def test_invalid_subset_sizes_are_rejected(self):
        with self.assertRaises(ValueError):
            get_dataloaders(subset_size=8, train_size=8, download=False)


if __name__ == "__main__":
    unittest.main()
