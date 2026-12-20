"""
dataset.py
----------
Handles downloading, extracting, verifying, and loading the Berkeley
Segmentation Dataset and Benchmark (BSDS500).

Parses both RGB images (.jpg) and multiple human ground-truth annotations (.mat)
for the official 'train' (200), 'val' (100), and 'test' (200) partitions.
"""

import os
import shutil
import tarfile
import urllib.request
import zipfile
import numpy as np
from PIL import Image
from scipy.io import loadmat
from config import DATA_ROOT, SPLIT_COUNTS

# Primary Berkeley EECS archive and official GitHub mirror fallback
BSDS500_URLS = [
    "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz",
    "https://github.com/BIDS/BSDS500/archive/refs/heads/master.zip",
]


def download_and_extract_bsds500(base_dir: str = "data"):
    """
    Download and unpack BSDS500 if not already present locally.
    Uses a browser User-Agent header so the university server allows the request.
    """
    if os.path.exists(DATA_ROOT):
        print(f"[INFO] BSDS500 already exists at {DATA_ROOT}")
        return

    os.makedirs(base_dir, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    for url in BSDS500_URLS:
        filename = os.path.basename(url)
        archive_path = os.path.join(base_dir, filename)
        try:
            print(f"[INFO] Trying download from {url}...")
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp, open(archive_path, "wb") as out:
                shutil.copyfileobj(resp, out)
            print("[INFO] Download complete. Extracting...")

            if filename.endswith(".tgz"):
                with tarfile.open(archive_path, "r:gz") as tar:
                    tar.extractall(path=base_dir)
            elif filename.endswith(".zip"):
                with zipfile.ZipFile(archive_path, "r") as zf:
                    zf.extractall(path=base_dir)
                # Align GitHub mirror directory structure with standard DATA_ROOT
                extracted_root = os.path.join(base_dir, "BSDS500-master", "BSDS500", "data")
                os.makedirs(os.path.dirname(DATA_ROOT), exist_ok=True)
                shutil.move(extracted_root, DATA_ROOT)

            if os.path.exists(DATA_ROOT):
                print(f"[INFO] Dataset ready at {DATA_ROOT}")
                return
        except Exception as e:
            print(f"[WARN] Failed with {url}: {e}")

    raise RuntimeError("Could not download BSDS500 from any mirror.")


class BSDS500Dataset:
    """
    Provides deterministic, indexed access to a BSDS500 split ('train', 'val', or 'test').
    Each item returns the RGB image along with all human segmentation & boundary maps.
    """

    def __init__(self, split: str = "val", data_root: str = DATA_ROOT):
        assert split in ("train", "val", "test"), f"Invalid split: {split}"
        self.split = split
        self.img_dir = os.path.join(data_root, "images", split)
        self.gt_dir = os.path.join(data_root, "groundTruth", split)

        if not os.path.exists(self.img_dir):
            raise FileNotFoundError(
                f"Split directory not found: {self.img_dir}. Run download_and_extract_bsds500() first."
            )

        # Sort image IDs alphabetically to guarantee deterministic ordering across OSes
        self.image_ids = sorted([
            os.path.splitext(f)[0]
            for f in os.listdir(self.img_dir)
            if f.lower().endswith(".jpg")
        ])

        # Verify split integrity against official BSDS500 counts
        expected = SPLIT_COUNTS[split]
        assert len(self.image_ids) == expected, (
            f"Expected {expected} images in '{split}', found {len(self.image_ids)}"
        )

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> dict:
        img_id = self.image_ids[idx]
        img_path = os.path.join(self.img_dir, f"{img_id}.jpg")
        gt_path = os.path.join(self.gt_dir, f"{img_id}.mat")

        # Load image as standard (H, W, 3) uint8 RGB array
        image = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)

        # Extract all human annotator masks from the nested MATLAB struct
        mat = loadmat(gt_path)
        gt_entries = mat["groundTruth"][0]
        human_segmentations = []
        human_boundaries = []

        for entry in gt_entries:
            seg = entry["Segmentation"][0, 0].astype(np.int32)
            bnd = entry["Boundaries"][0, 0].astype(bool)
            human_segmentations.append(seg)
            human_boundaries.append(bnd)

        return {
            "id": img_id,
            "image": image,                       # (H, W, 3) uint8 RGB
            "segmentations": human_segmentations, # List of (H, W) int32 region IDs
            "boundaries": human_boundaries,       # List of (H, W) bool boundary maps
        }


if __name__ == "__main__":
    download_and_extract_bsds500()
    for sp in ["train", "val", "test"]:
        ds = BSDS500Dataset(split=sp)
        sample = ds[0]
        print(
            f"Split '{sp}': {len(ds)} images | Sample ID: {sample['id']} | "
            f"Shape: {sample['image'].shape} | Human annotations: {len(sample['segmentations'])}"
        )