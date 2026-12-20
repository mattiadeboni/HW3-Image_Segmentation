# Unsupervised Image Segmentation on BSDS500

Reproducible unsupervised image segmentation pipeline comparing **K-Means**, **Gaussian Mixture Models (GMM via EM)**, and **Agglomerative Hierarchical Clustering (Ward linkage)** under **color-only** ($\lambda = 0$) and **color-and-position** ($\lambda > 0$) representations on the Berkeley Segmentation Dataset and Benchmark (**BSDS500**).

## Dataset Source and Terms of Use
- **Dataset:** Berkeley Segmentation Dataset and Benchmark (BSDS500), distributed by UC Berkeley EECS ([official page](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/)).
- **Terms of Use:** Provided for non-commercial academic research and educational purposes. `dataset.py` automatically downloads and verifies the official partitions (`train`: 200 images, `val`: 100 images, `test`: 200 images).

## Environment and Software Versions
Experiments were run on Python 3.11.9 (Windows 10 CPU environment) with the following package versions:
- `numpy == 2.4.6`
- `scipy == 1.17.1`
- `scikit-learn == 1.9.1`
- `scikit-image == 0.26.0`
- `pandas == 3.1.1`
- `Pillow >= 10.0.0`
- `matplotlib >= 3.7.0`
- `tqdm >= 4.65.0`

Install all dependencies via:
```bash
pip install -r requirements.txt
```

## Repository Structure
```text
Image-Segmentation/
├── README.md                    # Setup instructions, dataset details, and reproduction commands
├── requirements.txt             # Python package dependencies
├── config.py                    # Central configuration (RANDOM_SEED=42, SLIC settings, val grids)
├── dataset.py                   # Automatic BSDS500 downloader, split verifier, & .mat parser
├── features.py                  # RGB->CIELAB conversion, SLIC superpixels, & standardization
├── clustering.py                # K-Means, GMM (EM), and Agglomerative Hierarchical clustering
├── evaluation.py                # Hungarian mIoU, pixel ARI, and Boundary F1-score metrics
├── tune_val.py                  # Hyperparameter tuning strictly on the 'val' split (100 images)
├── run_test.py                  # Single held-out evaluation on the 'test' split (200 images)
├── visualize.py                 # Generates validation curve plots and qualitative test grids
└── results/
    ├── environment_versions.json # Logged runtime Python & library versions
    ├── val_tuning_results.csv    # Complete validation grid search logs
    ├── selected_params.json      # Validation-selected k* and lambda* hyperparameters
    ├── test_metrics.csv          # Final held-out test metrics (mean & std across 200 images)
    ├── test_per_image.csv        # Per-image test metrics
    └── figures/
        ├── val_lambda_curves.png     # Validation sensitivity plot at k*=6
        └── test_qualitative_grid.png # Qualitative comparison across 4 test images
```

## Reproducibility & Commands
All random seeds are fixed to `RANDOM_SEED = 42` across Python, NumPy, and Scikit-learn estimators (`config.py`). Agglomerative clustering is strictly deterministic; K-Means (`n_init=10`) and GMM (`n_init=5`) mitigate initialization variance via multiple restarts.

Run the full pipeline end-to-end with the following commands:
1. **Download and verify BSDS500 splits:**
   ```bash
   python dataset.py
   ```
2. **Tune $k$ and $\lambda$ on the validation split only (`val`, 100 images):**
   ```bash
   python tune_val.py
   ```
3. **Evaluate all 6 variants once on the held-out test split (`test`, 200 images):**
   ```bash
   python run_test.py
   ```
4. **Regenerate all report figures:**
   ```bash
   python visualize.py
   ```