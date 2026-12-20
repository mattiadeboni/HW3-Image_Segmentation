"""
run_test.py
-----------
Evaluates the selected clustering configurations ONCE on the held-out BSDS500
'test' split (200 images).

Reads 'results/selected_params.json' produced by tune_val.py, runs both
color-only (lambda=0) and color-and-position (lambda=lambda*) variants for
K-Means, GMM, and Agglomerative Hierarchical Clustering, and logs:
  - results/test_metrics.csv (aggregated mean/std across 200 test images)
  - results/test_per_image.csv (image-level scores for qualitative selection)
  - results/environment_versions.json (exact Python & library versions)
"""

import json
import os
import platform
import sys
import numpy as np
import pandas as pd
import scipy
import sklearn
import skimage
from tqdm import tqdm

from config import RANDOM_SEED, RESULTS_DIR, set_global_seeds
from dataset import BSDS500Dataset
from features import extract_superpixel_features, build_feature_matrix
from clustering import AVAILABLE_METHODS, run_clustering
from evaluation import evaluate_image


def log_environment(output_path: str):
    """Record exact Python and package versions for reproducibility."""
    env_info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "scikit-image": skimage.__version__,
        "pandas": pd.__version__,
        "random_seed": RANDOM_SEED,
    }
    with open(output_path, "w") as f:
        json.dump(env_info, f, indent=2)
    print("[INFO] Logged software environment:", env_info)


def main():
    set_global_seeds(RANDOM_SEED)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Record exact software versions
    log_environment(os.path.join(RESULTS_DIR, "environment_versions.json"))

    # Load validation-selected hyperparameters
    params_path = os.path.join(RESULTS_DIR, "selected_params.json")
    if not os.path.exists(params_path):
        raise FileNotFoundError(
            f"Missing {params_path}. Run tune_val.py first before evaluating on test."
        )
    with open(params_path, "r") as f:
        selected = json.load(f)

    best_k = int(selected["selected_k"])
    selected_lambdas = selected["selected_lambdas"]
    print(f"[INFO] Loaded validation parameters: k={best_k}, lambdas={selected_lambdas}")

    # Load held-out test dataset (200 images)
    print("[INFO] Loading BSDS500 'test' split (200 images)...")
    test_ds = BSDS500Dataset(split="test")

    # Precompute SLIC superpixels once per test image
    print("[INFO] Extracting SLIC superpixels for test images...")
    test_cache = []
    for idx in tqdm(range(len(test_ds)), desc="Superpixels (test)"):
        sample = test_ds[idx]
        sp_data = extract_superpixel_features(sample["image"])
        test_cache.append({
            "id": sample["id"],
            "sp_data": sp_data,
            "gt_segmentations": sample["segmentations"],
            "gt_boundaries": sample["boundaries"],
        })

    summary_rows = []
    per_image_rows = []

    print("[INFO] Evaluating all 6 method variants on held-out test set...")
    for method in AVAILABLE_METHODS:
        variants = [
            ("Color-only", 0.0),
            ("Color+Pos", float(selected_lambdas[method])),
        ]
        for variant_name, lam in variants:
            mious, aris, bf1s, runtimes_ms, regions = [], [], [], [], []

            for item in tqdm(test_cache, desc=f"{method} ({variant_name})", leave=False):
                feats = build_feature_matrix(item["sp_data"], spatial_weight=lam)
                res = run_clustering(
                    features=feats,
                    sp_map=item["sp_data"]["sp_map"],
                    method=method,
                    n_clusters=best_k,
                    seed=RANDOM_SEED,
                )
                scores = evaluate_image(
                    pred_labels=res["labels"],
                    gt_segmentations=item["gt_segmentations"],
                    gt_boundaries=item["gt_boundaries"],
                )

                mious.append(scores["miou"])
                aris.append(scores["ari"])
                bf1s.append(scores["boundary_f1"])
                runtimes_ms.append(res["runtime"] * 1000.0)
                regions.append(res["n_regions"])

                per_image_rows.append({
                    "image_id": item["id"],
                    "method": method,
                    "variant": variant_name,
                    "lambda": lam,
                    "miou": scores["miou"],
                    "ari": scores["ari"],
                    "boundary_f1": scores["boundary_f1"],
                    "regions": res["n_regions"],
                    "runtime_ms": res["runtime"] * 1000.0,
                })

            summary_rows.append({
                "Method": method,
                "Variant": variant_name,
                "k": best_k,
                "lambda": lam,
                "mIoU_mean": float(np.mean(mious)),
                "mIoU_std": float(np.std(mious)),
                "ARI_mean": float(np.mean(aris)),
                "ARI_std": float(np.std(aris)),
                "BF1_mean": float(np.mean(bf1s)),
                "BF1_std": float(np.std(bf1s)),
                "Regions_mean": float(np.mean(regions)),
                "Runtime_ms_mean": float(np.mean(runtimes_ms)),
                "Runtime_ms_std": float(np.std(runtimes_ms)),
            })

    summary_df = pd.DataFrame(summary_rows)
    per_image_df = pd.DataFrame(per_image_rows)

    summary_csv = os.path.join(RESULTS_DIR, "test_metrics.csv")
    per_image_csv = os.path.join(RESULTS_DIR, "test_per_image.csv")
    summary_df.to_csv(summary_csv, index=False)
    per_image_df.to_csv(per_image_csv, index=False)

    print("\n=== HELD-OUT TEST SET RESULTS (BSDS500, N=200) ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\n[INFO] Saved summary metrics to {summary_csv}")
    print(f"[INFO] Saved per-image metrics to {per_image_csv}")


if __name__ == "__main__":
    main()