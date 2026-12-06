"""Compare K-Means and GMM on raw, PCA, and autoencoder representations."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score, normalized_mutual_info_score,
    silhouette_score,
)

def cluster_purity(y_true, y_pred):
    contingency = pd.crosstab(y_pred, y_true).to_numpy()
    return contingency.max(axis=1).sum() / contingency.sum()

def evaluate_clustering(X, y, algorithm="kmeans", n_clusters=10, seed=42):
    if algorithm == "kmeans":
        estimator = KMeans(
            n_clusters=n_clusters, init="k-means++", n_init=10,
            max_iter=300, random_state=seed,
        )
        predictions = estimator.fit_predict(X)
        converged = True
        iterations = int(estimator.n_iter_)
    elif algorithm == "gmm":
        estimator = GaussianMixture(
            n_components=n_clusters, covariance_type="diag",
            n_init=2, max_iter=100, reg_covar=1e-5,
            random_state=seed,
        )
        predictions = estimator.fit_predict(X)
        converged = bool(estimator.converged_)
        iterations = int(estimator.n_iter_)
    else:
        raise ValueError("algorithm must be 'kmeans' or 'gmm'")

    sample_size = min(2000, len(X))
    return {
        "algorithm": algorithm,
        "ARI": adjusted_rand_score(y, predictions),
        "NMI": normalized_mutual_info_score(y, predictions),
        "Silhouette": silhouette_score(
            X, predictions, sample_size=sample_size, random_state=seed
        ),
        "Purity": cluster_purity(y, predictions),
        "Converged": converged,
        "Iterations": iterations,
    }, predictions

def compare_representations(raw, latent, labels, output_dir="outputs", seed=42):
    if raw.ndim != 2 or latent.ndim != 2 or labels.ndim != 1:
        raise ValueError("Expected 2D raw/latent features and 1D labels.")
    if len(raw) != len(latent) or len(raw) != len(labels):
        raise ValueError("Raw features, latent features, and labels must be aligned.")
    if len(raw) < 2 or raw.shape[1] < 2 or latent.shape[1] < 1:
        raise ValueError("Need at least two samples, two raw features, and one latent feature.")

    output_dir = Path(output_dir)
    (output_dir / "plots").mkdir(parents=True, exist_ok=True)
    pca = PCA(n_components=2, random_state=seed)
    pca_2d = pca.fit_transform(raw)
    autoencoder_name = f"Autoencoder latent ({latent.shape[1]}D)"
    representations = {
        "Raw pixels": raw,
        "PCA 2D": pca_2d,
        autoencoder_name: latent,
    }

    rows = []
    predictions_by_name = {}
    for name, features in representations.items():
        for algorithm in ("kmeans", "gmm"):
            metrics, predictions = evaluate_clustering(
                features, labels, algorithm=algorithm, seed=seed
            )
            rows.append({"Representation": name, **metrics})
            predictions_by_name[(name, algorithm)] = predictions

    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "comparison.csv", index=False)

    # Plot the AE latent representation with K-Means assignments.
    ae_features = latent[:, :2]
    if ae_features.shape[1] == 1:
        ae_features = np.column_stack((ae_features[:, 0], np.zeros(len(ae_features))))
    ae_labels = predictions_by_name[(autoencoder_name, "kmeans")]
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        ae_features[:, 0], ae_features[:, 1], c=ae_labels,
        s=8, alpha=0.65, cmap="tab10",
    )
    ax.set_title(f"Autoencoder latent space ({latent.shape[1]}D) — K-Means clusters")
    ax.set_xlabel("Latent dimension 1")
    ax.set_ylabel("Latent dimension 2")
    fig.colorbar(scatter, ax=ax, label="Cluster")
    fig.tight_layout()
    fig.savefig(output_dir / "plots" / "latent_space_kmeans.png", dpi=160)
    plt.close(fig)
    return results, predictions_by_name

def main():
    parser = argparse.ArgumentParser(description="Run clustering comparisons.")
    parser.add_argument("--features", default="outputs/features.npz")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    data = np.load(args.features)
    results, _ = compare_representations(
        data["raw"],
        data["latent"],
        data["labels"],
        args.output_dir,
        seed=args.seed,
    )
    print(results.to_string(index=False))

if __name__ == "__main__":
    main()
