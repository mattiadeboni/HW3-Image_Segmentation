"""
clustering.py
-------------
Implements the three unsupervised clustering algorithms compared in this study:
1. K-Means (k-means++ initialization, 10 restarts)
2. Gaussian Mixture Model via EM (full covariance, k-means init, 5 restarts)
3. Agglomerative Hierarchical Clustering (Ward linkage, deterministic)

Maps superpixel-level cluster assignments back to full-resolution pixel masks
and measures execution runtime per image.
"""

import time
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from config import RANDOM_SEED

AVAILABLE_METHODS = ["kmeans", "gmm", "hierarchical"]


def run_clustering(
    features: np.ndarray,
    sp_map: np.ndarray,
    method: str,
    n_clusters: int,
    seed: int = RANDOM_SEED,
) -> dict:
    """
    Cluster superpixel feature vectors into `n_clusters` groups and project
    the resulting labels back onto the full (H, W) pixel grid.

    Returns:
      - 'labels': (H, W) int32 pixel segmentation mask
      - 'n_regions': int count of distinct non-empty cluster regions produced
      - 'runtime': float wall-clock time in seconds (clustering + projection)
    """
    assert method in AVAILABLE_METHODS, f"Unknown method '{method}'. Choose from {AVAILABLE_METHODS}"

    # Ensure we do not request more clusters than available superpixels
    effective_k = min(n_clusters, features.shape[0])

    start_time = time.perf_counter()

    if method == "kmeans":
        # K-Means minimizes within-cluster sum of squared Euclidean distances
        model = KMeans(
            n_clusters=effective_k,
            init="k-means++",
            n_init=10,
            max_iter=300,
            tol=1e-4,
            random_state=seed,
        )
        sp_labels = model.fit_predict(features)

    elif method == "gmm":
        # GMM fits elliptical Gaussian components via Expectation-Maximization
        model = GaussianMixture(
            n_components=effective_k,
            covariance_type="full",
            init_params="kmeans",
            n_init=5,
            max_iter=200,
            tol=1e-3,
            reg_covar=1e-5,
            random_state=seed,
        )
        sp_labels = model.fit_predict(features)

    elif method == "hierarchical":
        # Agglomerative clustering with Ward linkage (deterministic, no random seed needed)
        model = AgglomerativeClustering(
            n_clusters=effective_k,
            metric="euclidean",
            linkage="ward",
        )
        sp_labels = model.fit_predict(features)

    # Project superpixel cluster IDs back to every pixel in the original (H, W) image
    pixel_labels = sp_labels[sp_map].astype(np.int32)
    elapsed = time.perf_counter() - start_time

    # Count actual non-empty regions produced (GMM can occasionally leave empty components)
    n_regions = int(len(np.unique(pixel_labels)))

    return {
        "labels": pixel_labels,
        "n_regions": n_regions,
        "runtime": elapsed,
    }


if __name__ == "__main__":
    # Quick sanity check on a single validation image
    from dataset import BSDS500Dataset
    from features import extract_superpixel_features, build_feature_matrix
    from config import set_global_seeds

    set_global_seeds()
    val_ds = BSDS500Dataset(split="val")
    sample = val_ds[0]

    sp_data = extract_superpixel_features(sample["image"])
    print(f"Image {sample['id']} -> Extracted {sp_data['num_superpixels']} superpixels.")

    for lam in [0.0, 1.0]:
        feats = build_feature_matrix(sp_data, spatial_weight=lam)
        mode = "Color-only" if lam == 0.0 else f"Color+Pos (lambda={lam})"
        for m in AVAILABLE_METHODS:
            res = run_clustering(feats, sp_data["sp_map"], method=m, n_clusters=8)
            print(
                f"  [{mode:22s}] {m:13s} | Regions: {res['n_regions']}/8 | "
                f"Runtime: {res['runtime']*1000:.1f} ms"
            )