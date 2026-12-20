"""
visualize.py
------------
Generates publication-ready figures for the segmentation report:
  1. results/figures/val_lambda_curves.png: Validation metric curves vs. lambda at k*.
  2. results/figures/test_qualitative_grid.png: Side-by-side visual comparison on
     representative test images (successes and failure cases) showing input image,
     human ground truth, and all 6 clustering outputs (mean-color fill + boundaries).
"""

import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.color import label2rgb
from skimage.segmentation import mark_boundaries

from config import FIGURES_DIR, RANDOM_SEED, RESULTS_DIR, set_global_seeds
from dataset import BSDS500Dataset
from features import extract_superpixel_features, build_feature_matrix
from clustering import AVAILABLE_METHODS, run_clustering


def render_segmentation(image: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """
    Render a segmentation mask by coloring each region with its average RGB color
    and highlighting region boundaries in bright yellow for visual clarity.
    """
    avg_colored = label2rgb(labels, image=image, kind="avg", bg_label=-1)
    with_bounds = mark_boundaries(avg_colored, labels, color=(1.0, 0.85, 0.0), mode="thick")
    return with_bounds


def plot_validation_curves(val_csv_path: str, best_k: int, output_path: str):
    """Plot validation mIoU, ARI, and Boundary F1 vs. spatial weight lambda at k*."""
    df = pd.read_csv(val_csv_path)
    sub = df[df["k"] == best_k].copy()

    metrics = [
        ("val_miou", "Validation mIoU"),
        ("val_ari", "Validation Pixel ARI"),
        ("val_boundary_f1", "Validation Boundary F1"),
    ]
    method_styles = {
        "kmeans": ("K-Means", "o-", "#1f77b4"),
        "gmm": ("GMM (EM)", "s--", "#d62728"),
        "hierarchical": ("Hierarchical (Ward)", "^-.", "#2ca02c"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), dpi=200)
    for ax, (col, title) in zip(axes, metrics):
        for method, (label, style, color) in method_styles.items():
            m_df = sub[sub["method"] == method].sort_values("lambda")
            ax.plot(
                m_df["lambda"],
                m_df[col],
                style,
                color=color,
                linewidth=1.8,
                markersize=5,
                label=label,
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(r"Spatial Weight $\lambda$", fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.set_xticks([0.0, 0.25, 0.5, 1.0, 1.5, 2.0])

    axes[0].legend(frameon=True, fontsize=8.5, loc="best")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved validation curve plot to {output_path}")


def plot_qualitative_examples(
    test_ds: BSDS500Dataset,
    per_image_csv: str,
    best_k: int,
    selected_lambdas: dict,
    output_path: str,
):
    """
    Select 4 diverse test images (2 high-ARI clear scenes, 2 low-ARI challenging scenes)
    and plot Input, Human GT, and all 6 clustering outputs side-by-side.
    """
    df = pd.read_csv(per_image_csv, dtype={"image_id": str})
    # Rank images by mean ARI across all variants
    img_scores = df.groupby("image_id")["ari"].mean().sort_values(ascending=False)

    # Pick 2 top-performing examples and 2 challenging low-scoring examples
    chosen_ids = [
        img_scores.index[0],
        img_scores.index[5],
        img_scores.index[-6],
        img_scores.index[-1],
    ]
    row_tags = ["Success #1", "Success #2", "Challenging #1", "Challenging #2"]
    id_to_idx = {img_id: idx for idx, img_id in enumerate(test_ds.image_ids)}

    col_titles = [
        "Input Image",
        "Human GT (Annot. 1)",
        "K-Means\n(Color-only)",
        f"K-Means\n(Color+Pos, $\\lambda$={selected_lambdas['kmeans']})",
        "GMM (EM)\n(Color-only)",
        f"GMM (EM)\n(Color+Pos, $\\lambda$={selected_lambdas['gmm']})",
        "Hierarchical\n(Color-only)",
        f"Hierarchical\n(Color+Pos, $\\lambda$={selected_lambdas['hierarchical']})",
    ]

    fig, axes = plt.subplots(len(chosen_ids), len(col_titles), figsize=(18, 8.2), dpi=200)

    for r, (img_id, tag) in enumerate(zip(chosen_ids, row_tags)):
        sample = test_ds[id_to_idx[img_id]]
        image = sample["image"]
        gt_seg = sample["segmentations"][0]
        sp_data = extract_superpixel_features(image)

        panels = [
            image,
            render_segmentation(image, gt_seg),
        ]

        for method in AVAILABLE_METHODS:
            for lam in [0.0, float(selected_lambdas[method])]:
                feats = build_feature_matrix(sp_data, spatial_weight=lam)
                res = run_clustering(
                    features=feats,
                    sp_map=sp_data["sp_map"],
                    method=method,
                    n_clusters=best_k,
                    seed=RANDOM_SEED,
                )
                panels.append(render_segmentation(image, res["labels"]))

        for c, panel in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(panel)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=9.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{tag}\n(ID: {img_id})", fontsize=9, fontweight="bold")

    plt.tight_layout(pad=0.4)
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved qualitative segmentation grid to {output_path}")
    print(f"[INFO] Selected qualitative image IDs: {list(zip(row_tags, chosen_ids))}")


def main():
    set_global_seeds(RANDOM_SEED)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    with open(os.path.join(RESULTS_DIR, "selected_params.json"), "r") as f:
        selected = json.load(f)
    best_k = int(selected["selected_k"])
    selected_lambdas = selected["selected_lambdas"]

    plot_validation_curves(
        val_csv_path=os.path.join(RESULTS_DIR, "val_tuning_results.csv"),
        best_k=best_k,
        output_path=os.path.join(FIGURES_DIR, "val_lambda_curves.png"),
    )

    test_ds = BSDS500Dataset(split="test")
    plot_qualitative_examples(
        test_ds=test_ds,
        per_image_csv=os.path.join(RESULTS_DIR, "test_per_image.csv"),
        best_k=best_k,
        selected_lambdas=selected_lambdas,
        output_path=os.path.join(FIGURES_DIR, "test_qualitative_grid.png"),
    )


if __name__ == "__main__":
    main()