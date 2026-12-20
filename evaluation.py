"""
evaluation.py
-------------
Computes the three required segmentation evaluation metrics against multiple
human ground-truth annotations per image:
  1. mean Intersection over Union (mIoU) via optimal Hungarian bipartite matching
  2. Pixel-level Adjusted Rand Index (ARI) via exact contingency-table combinatorics
  3. Boundary F-score within a stated pixel distance tolerance (BOUNDARY_TOLERANCE_PX)

Scores are computed individually against every human annotation for an image
and averaged across annotators to handle segmentation granularity ambiguity.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.optimize import linear_sum_assignment
from skimage.segmentation import find_boundaries
from config import BOUNDARY_TOLERANCE_PX


def _contingency_matrix(pred_labels: np.ndarray, gt_labels: np.ndarray) -> np.ndarray:
    """
    Build a (K_pred, R_gt) contingency matrix C where C[i, j] is the pixel overlap
    between predicted region i and ground-truth region j.
    """
    _, pred_inv = np.unique(pred_labels.ravel(), return_inverse=True)
    _, gt_inv = np.unique(gt_labels.ravel(), return_inverse=True)

    n_pred = int(pred_inv.max()) + 1
    n_gt = int(gt_inv.max()) + 1

    # Fast 2D histogram via linear indexing and np.bincount
    linear_idx = pred_inv * n_gt + gt_inv
    counts = np.bincount(linear_idx, minlength=n_pred * n_gt)
    return counts.reshape(n_pred, n_gt)


def compute_miou_and_ari(pred_labels: np.ndarray, gt_labels: np.ndarray) -> tuple[float, float]:
    """
    Compute Hungarian-matched mIoU and exact pixel-level ARI from the contingency table.
    """
    C = _contingency_matrix(pred_labels, gt_labels).astype(np.float64)
    n_pred, n_gt = C.shape

    # --- 1. Hungarian-matched mIoU ---
    pred_areas = C.sum(axis=1, keepdims=True)  # (n_pred, 1)
    gt_areas = C.sum(axis=0, keepdims=True)    # (1, n_gt)
    union = pred_areas + gt_areas - C
    iou_matrix = np.where(union > 0, C / union, 0.0)

    # Maximize total IoU via minimum-weight bipartite matching on -IoU
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)
    matched_iou_sum = iou_matrix[row_ind, col_ind].sum()

    # Divide by max(n_pred, n_gt) so unmatched regions (over/under-segmentation) score 0
    miou = float(matched_iou_sum / max(n_pred, n_gt))

    # --- 2. Exact Pixel-Level Adjusted Rand Index (ARI) ---
    n_pixels = C.sum()
    if n_pixels <= 1:
        return miou, 1.0

    # Combinatorial pairs: n * (n - 1) / 2
    sum_comb_c = np.sum(C * (C - 1.0)) / 2.0
    sum_comb_a = np.sum(pred_areas * (pred_areas - 1.0)) / 2.0
    sum_comb_b = np.sum(gt_areas * (gt_areas - 1.0)) / 2.0
    total_pairs = n_pixels * (n_pixels - 1.0) / 2.0

    expected_index = (sum_comb_a * sum_comb_b) / total_pairs
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected_index

    if abs(denom) < 1e-12:
        ari = 1.0 if abs(sum_comb_c - expected_index) < 1e-12 else 0.0
    else:
        ari = float((sum_comb_c - expected_index) / denom)

    return miou, ari


def compute_boundary_fscore(
    pred_labels: np.ndarray,
    gt_boundary: np.ndarray,
    tolerance_px: int = BOUNDARY_TOLERANCE_PX,
) -> float:
    """
    Compute Boundary F1-score between predicted region edges and a binary ground-truth
    boundary map, allowing matches within `tolerance_px` Euclidean pixel distance.
    """
    pred_boundary = find_boundaries(pred_labels, mode="thin")

    n_pred_bnd = int(pred_boundary.sum())
    n_gt_bnd = int(gt_boundary.sum())

    if n_pred_bnd == 0 and n_gt_bnd == 0:
        return 1.0
    if n_pred_bnd == 0 or n_gt_bnd == 0:
        return 0.0

    # Distance from every pixel to the nearest ground-truth boundary pixel
    dist_to_gt = distance_transform_edt(~gt_boundary)
    # Distance from every pixel to the nearest predicted boundary pixel
    dist_to_pred = distance_transform_edt(~pred_boundary)

    # Precision: predicted boundary pixels within tolerance of a GT boundary
    matched_pred = np.sum(dist_to_gt[pred_boundary] <= tolerance_px)
    precision = matched_pred / n_pred_bnd

    # Recall: GT boundary pixels within tolerance of a predicted boundary
    matched_gt = np.sum(dist_to_pred[gt_boundary] <= tolerance_px)
    recall = matched_gt / n_gt_bnd

    if (precision + recall) < 1e-12:
        return 0.0

    return float(2.0 * precision * recall / (precision + recall))


def evaluate_image(
    pred_labels: np.ndarray,
    gt_segmentations: list[np.ndarray],
    gt_boundaries: list[np.ndarray],
    tolerance_px: int = BOUNDARY_TOLERANCE_PX,
) -> dict:
    """
    Evaluate a single image's predicted segmentation against all human annotations,
    returning the mean mIoU, ARI, and Boundary F-score across annotators.
    """
    mious, aris, fscores = [], [], []

    for gt_seg, gt_bnd in zip(gt_segmentations, gt_boundaries):
        miou, ari = compute_miou_and_ari(pred_labels, gt_seg)
        bf1 = compute_boundary_fscore(pred_labels, gt_bnd, tolerance_px=tolerance_px)
        mious.append(miou)
        aris.append(ari)
        fscores.append(bf1)

    return {
        "miou": float(np.mean(mious)),
        "ari": float(np.mean(aris)),
        "boundary_f1": float(np.mean(fscores)),
    }