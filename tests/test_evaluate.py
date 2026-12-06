import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.evaluate import (
    cluster_purity,
    compare_representations,
    evaluate_clustering,
)


class ClusteringEvaluationTests(unittest.TestCase):
    def test_purity_and_clustering_metrics(self):
        labels = np.repeat([0, 1], 20)
        features = np.concatenate(
            (
                np.random.default_rng(1).normal(-3, 0.1, size=(20, 2)),
                np.random.default_rng(2).normal(3, 0.1, size=(20, 2)),
            )
        )

        self.assertEqual(cluster_purity(labels, np.repeat([4, 7], 20)), 1.0)
        for algorithm in ("kmeans", "gmm"):
            metrics, predictions = evaluate_clustering(
                features,
                labels,
                algorithm=algorithm,
                n_clusters=2,
                seed=42,
            )
            repeated_metrics, repeated_predictions = evaluate_clustering(
                features,
                labels,
                algorithm=algorithm,
                n_clusters=2,
                seed=42,
            )
            self.assertEqual(len(predictions), len(labels))
            self.assertGreater(metrics["ARI"], 0.9)
            self.assertGreater(metrics["NMI"], 0.9)
            self.assertGreaterEqual(metrics["Purity"], 0.9)
            self.assertTrue(np.isfinite(metrics["Silhouette"]))
            self.assertEqual(metrics, repeated_metrics)
            self.assertTrue(np.array_equal(predictions, repeated_predictions))

    def test_comparison_clusters_full_latent_and_saves_plot(self):
        raw = np.arange(48, dtype=float).reshape(12, 4)
        latent = np.arange(60, dtype=float).reshape(12, 5)
        labels = np.arange(12) % 3
        observed_shapes = []

        def fake_evaluation(features, _labels, algorithm, seed):
            observed_shapes.append((features.shape, algorithm, seed))
            return {"algorithm": algorithm}, np.arange(len(features)) % 2

        with tempfile.TemporaryDirectory() as directory:
            with patch("src.evaluate.evaluate_clustering", side_effect=fake_evaluation):
                results, predictions = compare_representations(
                    raw,
                    latent,
                    labels,
                    output_dir=directory,
                    seed=9,
                )

            self.assertTrue((Path(directory) / "comparison.csv").is_file())
            self.assertTrue(
                (Path(directory) / "plots" / "latent_space_kmeans.png").is_file()
            )

        autoencoder_shapes = [
            shape for shape, _algorithm, _seed in observed_shapes if shape[1] == 5
        ]
        self.assertEqual(autoencoder_shapes, [(12, 5), (12, 5)])
        self.assertTrue(all(seed == 9 for _shape, _algorithm, seed in observed_shapes))
        self.assertIn("Autoencoder latent (5D)", results["Representation"].tolist())
        self.assertEqual(len(predictions[("Autoencoder latent (5D)", "kmeans")]), 12)

    def test_comparison_rejects_misaligned_inputs(self):
        with self.assertRaisesRegex(ValueError, "must be aligned"):
            compare_representations(
                np.zeros((4, 3)),
                np.zeros((3, 2)),
                np.zeros(4),
            )


if __name__ == "__main__":
    unittest.main()
