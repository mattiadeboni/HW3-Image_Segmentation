"""
config.py
---------
Central configuration file for the BSDS500 image segmentation pipeline.
Stores all random seeds, dataset paths, preprocessing parameters, and
hyperparameter search grids in one place to guarantee reproducibility and
prevent accidental data leakage between validation and test splits.
"""

import os
import random
import numpy as np

# Global random seed applied across Python, NumPy, and Scikit-learn estimators
RANDOM_SEED = 42


def set_global_seeds(seed: int = RANDOM_SEED):
    """Initialize all random number generators for deterministic runs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# Official BSDS500 directory layout and expected image counts per split
DATA_ROOT = os.path.join("data", "BSR", "BSDS500", "data")
SPLIT_COUNTS = {
    "train": 200,
    "val": 100,
    "test": 200,
}

# SLIC superpixel parameters (shared across all clustering methods for fairness)
# Low compactness (1.0) lets superpixels follow color edges rather than square grids
SLIC_N_SEGMENTS = 400
SLIC_COMPACTNESS = 1.0
SLIC_SIGMA = 1.0

# Hyperparameter candidate grids (evaluated STRICTLY on the 'val' split)
VAL_K_CANDIDATES = [4, 6, 8, 10, 12]
VAL_LAMBDA_CANDIDATES = [0.25, 0.5, 1.0, 1.5, 2.0]

# Pixel distance tolerance (~0.4% of ~578px image diagonal) for Boundary F-score
BOUNDARY_TOLERANCE_PX = 2

# Output directories for logs, metrics tables, and figures
RESULTS_DIR = "results"
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")