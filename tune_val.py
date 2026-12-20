"""
tune_val.py
-----------
Performs hyperparameter selection STRICTLY on the BSDS500 'val' split (100 images)
to avoid any test set leakage.

1. Evaluates k in VAL_K_CANDIDATES and lambda in [0.0] + VAL_LAMBDA_CANDIDATES
   across K-Means, GMM, and Agglomerative Hierarchical Clustering.
2. Logs all validation metrics to 'results/val_tuning_results.csv'.
3. Selects:
   - A single consistent number of regions k* across all methods (maximizing mean
     composite score across methods on color+position) for the principal comparison.
   - The optimal spatial weight lambda* > 0 per method at k*.
4. Saves chosen hyperparameters to 'results/selected_params.json'.
"""

import json
import os
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import (
    RANDOM_SEED,
    RESULTS_DIR,
    VAL_K_CANDIDATES,
    VAL_LAMBDA_CANDIDATES,
    set_global_seeds,
)
from dataset import BSDS500Dataset
from features import extract_superpixel_features, build_feature_matrix
from clustering import AVAILABLE_METHODS, run_clustering
from evaluation import evaluate_image


def main():
    set_global_seeds(RANDOM_SEED)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("[INFO] Loading BSDS500 'val' split (100 images)...")
    val_ds = BSDS500Dataset(split="val")

    # Precompute SLIC superpixels and base normalized features once for all val images
    print("[INFO] Precomputing SLIC superpixels for validation images...")
    val_cache = []
    for idx in tqdm(range(len(val_ds)), desc="Superpixels (val)"):
        sample = val_ds[idx]
        sp_data = extract_superpixel_features(sample["image"])
        val_cache.append({
            "id": sample["id"],
            "sp_data": sp_data,
            "gt_segmentations": sample["segmentations"],
            "gt_boundaries": sample["boundaries"],
        })

    lambda_grid = [0.0] + list(VAL_LAMBDA_CANDIDATES)
    records = []

    print(f"[INFO] Running validation grid search: k={VAL_K_CANDIDATES}, lambda={lambda_grid}")
    for k in VAL_K_CANDIDATES:
        for lam in lambda_grid:
            mode = "color_only" if lam == 0.0 else "color_pos"
            for method in AVAILABLE_METHODS:
                mious, aris, bf1s, runtimes, regions = [], [], [], [], []

                for item in val_cache:
                    feats = build_feature_matrix(item["sp_data"], spatial_weight=lam)
                    res = run_clustering(
                        features=feats,
                        sp_map=item["sp_data"]["sp_map"],
                        method=method,
                        n_clusters=k,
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
                    runtimes.append(res["runtime"])
                    regions.append(res["n_regions"])

                mean_miou = float(np.mean(mious))
                mean_ari = float(np.mean(aris))
                mean_bf1 = float(np.mean(bf1s))
                # Balanced composite score across the 3 required metrics
                composite = (mean_miou + mean_ari + mean_bf1) / 3.0

                records.append({
                    "method": method,
                    "mode": mode,
                    "k": k,
                    "lambda": lam,
                    "val_miou": mean_miou,
                    "val_ari": mean_ari,
                    "val_boundary_f1": mean_bf1,
                    "val_composite": composite,
                    "val_regions": float(np.mean(regions)),
                    "val_runtime_ms": float(np.mean(runtimes) * 1000.0),
                })

                print(
                    f"  k={k:2d} | lam={lam:4.2f} | {method:12s} | "
                    f"mIoU={mean_miou:.4f} | ARI={mean_ari:.4f} | BF1={mean_bf1:.4f} | "
                    f"Comp={composite:.4f}"
                )

    df = pd.DataFrame(records)
    csv_path = os.path.join(RESULTS_DIR, "val_tuning_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Saved full validation logs to {csv_path}")

    # Select single best k* across all methods (on color+pos) so k is consistent in test
    color_pos_df = df[df["mode"] == "color_pos"]
    best_per_k = color_pos_df.groupby(["k", "method"])["val_composite"].max().reset_index()
    k_scores = best_per_k.groupby("k")["val_composite"].mean()
    best_k = int(k_scores.idxmax())

    # At best_k, select the best spatial weight lambda* > 0 for each method
    selected_lambdas = {}
    for method in AVAILABLE_METHODS:
        sub = color_pos_df[(color_pos_df["k"] == best_k) & (color_pos_df["method"] == method)]
        best_row = sub.loc[sub["val_composite"].idxmax()]
        selected_lambdas[method] = float(best_row["lambda"])

    selected_config = {
        "random_seed": RANDOM_SEED,
        "selected_k": best_k,
        "selected_lambdas": selected_lambdas,
        "selection_criterion": "Mean composite score (mIoU + ARI + Boundary F1)/3 on BSDS500 val split",
    }

    json_path = os.path.join(RESULTS_DIR, "selected_params.json")
    with open(json_path, "w") as f:
        json.dump(selected_config, f, indent=2)

    print("\n[INFO] Selected Hyperparameters (from validation ONLY):")
    print(json.dumps(selected_config, indent=2))


if __name__ == "__main__":
    main()