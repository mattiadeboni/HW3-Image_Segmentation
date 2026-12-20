"""
features.py
-----------
Extracts superpixel-level color and spatial features from RGB images.

Pipeline per image:
1. Convert RGB uint8 image to perceptually uniform CIELAB color space.
2. Partition image into ~400 SLIC superpixels (with low compactness so
   boundaries follow color edges rather than rigid square grids).
3. Compute mean CIELAB color and normalized centroid (x, y) per superpixel.
4. Standardize color and spatial features to zero mean and unit variance,
   scaling spatial features by weight lambda (lambda=0 -> color-only).
"""

import numpy as np
from skimage.color import rgb2lab
from skimage.segmentation import slic
from config import SLIC_N_SEGMENTS, SLIC_COMPACTNESS, SLIC_SIGMA


def _standardize(arr: np.ndarray) -> np.ndarray:
    """Zero-mean, unit-variance standardization per column (safe against zero std)."""
    mean = arr.mean(axis=0, keepdims=True)
    std = arr.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (arr - mean) / std


def extract_superpixel_features(
    image: np.ndarray,
    n_segments: int = SLIC_N_SEGMENTS,
    compactness: float = SLIC_COMPACTNESS,
    sigma: float = SLIC_SIGMA,
) -> dict:
    """
    Compute SLIC superpixels and base standardized color + spatial features.

    Returns a dictionary containing:
      - 'sp_map': (H, W) int32 array mapping each pixel to superpixel ID 0..M-1
      - 'color_norm': (M, 3) float64 standardized CIELAB features per superpixel
      - 'spatial_norm': (M, 2) float64 standardized (x, y) centroids per superpixel
      - 'num_superpixels': int M
    """
    h, w, _ = image.shape

    # 1. Convert RGB to CIELAB (L* in [0, 100], a*, b* in [-128, 127])
    lab_image = rgb2lab(image)

    # 2. Compute SLIC superpixels with contiguous 0..M-1 labels
    sp_map = slic(
        image,
        n_segments=n_segments,
        compactness=compactness,
        sigma=sigma,
        start_label=0,
    ).astype(np.int32)

    num_sp = int(sp_map.max()) + 1

    # 3. Build normalized coordinate grids in [0, 1] independent of image orientation
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype(np.float64)
    x_grid /= max(w - 1, 1)
    y_grid /= max(h - 1, 1)

    # Fast vectorized aggregation per superpixel via np.bincount
    flat_sp = sp_map.ravel()
    counts = np.bincount(flat_sp, minlength=num_sp).astype(np.float64)
    counts = np.maximum(counts, 1.0)  # Safety guard

    mean_l = np.bincount(flat_sp, weights=lab_image[:, :, 0].ravel(), minlength=num_sp) / counts
    mean_a = np.bincount(flat_sp, weights=lab_image[:, :, 1].ravel(), minlength=num_sp) / counts
    mean_b = np.bincount(flat_sp, weights=lab_image[:, :, 2].ravel(), minlength=num_sp) / counts
    mean_x = np.bincount(flat_sp, weights=x_grid.ravel(), minlength=num_sp) / counts
    mean_y = np.bincount(flat_sp, weights=y_grid.ravel(), minlength=num_sp) / counts

    raw_color = np.column_stack([mean_l, mean_a, mean_b])
    raw_spatial = np.column_stack([mean_x, mean_y])

    # 4. Standardize color and spatial features so lambda=1 balances variance equally
    color_norm = _standardize(raw_color)
    spatial_norm = _standardize(raw_spatial)

    return {
        "sp_map": sp_map,
        "color_norm": color_norm,
        "spatial_norm": spatial_norm,
        "num_superpixels": num_sp,
    }


def build_feature_matrix(sp_data: dict, spatial_weight: float = 0.0) -> np.ndarray:
    """
    Construct the final feature matrix for clustering:
      - spatial_weight == 0.0 -> (M, 3) color-only features
      - spatial_weight >  0.0 -> (M, 5) [L, a, b, lambda*x, lambda*y] features
    """
    if spatial_weight == 0.0:
        return sp_data["color_norm"]
    weighted_spatial = sp_data["spatial_norm"] * float(spatial_weight)
    return np.hstack([sp_data["color_norm"], weighted_spatial])