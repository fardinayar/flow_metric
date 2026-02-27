"""
PyTorch Dataset for the flat-pool laminar channel-flow images.

Each __getitem__ returns a pair (img_i, img_j, c_ij) where
    c_ij = |mu_i - mu_j| / (mu_max - mu_min)  ∈ [0, 1]

Image pre-processing pipeline (applied to every image independently):
    1. Load PNG  →  float32 in [0, 1]
       Images were saved with a GLOBAL scale (u_max at mu_min), so brighter
       pixels mean higher velocity (lower viscosity). This amplitude
       difference is the signal the network must learn from — do NOT
       remove it with per-image normalization.
    2. Resize to input_size × input_size (bilinear)
    3. Duplicate single luminance channel → 3 channels

Augmentation (train split only, applied identically to both images in a pair):
    • Random horizontal flip
    • Random vertical flip
    • Random 90° rotation (k ∈ {0,1,2,3})
"""

import csv
import random
from itertools import combinations
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_float(path: Path) -> torch.Tensor:
    """Load a PNG and return a (1, H, W) float32 tensor in [0, 1].
    The global amplitude encoding is preserved — do not renormalise."""
    arr = np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)          # (1, H, W)


def _resize(t: torch.Tensor, size: int) -> torch.Tensor:
    """Bilinear resize (C, H, W) → (C, size, size)."""
    return F.interpolate(t.unsqueeze(0), size=(size, size),
                         mode="bilinear", align_corners=False).squeeze(0)


def _to_3ch(t: torch.Tensor) -> torch.Tensor:
    """(1, H, W) → (3, H, W) by repeating the channel."""
    return t.expand(3, -1, -1)


def _augment_pair(a: torch.Tensor, b: torch.Tensor
                  ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply the same random flip / rotation to both tensors (3, H, W)."""
    if random.random() > 0.5:
        a, b = a.flip(-1), b.flip(-1)      # horizontal flip
    if random.random() > 0.5:
        a, b = a.flip(-2), b.flip(-2)      # vertical flip
    k = random.randint(0, 3)
    if k:
        a = torch.rot90(a, k, dims=(-2, -1))
        b = torch.rot90(b, k, dims=(-2, -1))
    return a, b


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class LaminarPairDataset(Dataset):
    """
    Parameters
    ----------
    root        : dataset root (contains images/, index.csv, splits_*.txt)
    split       : "train" or "val"
    input_size  : images are resized to (input_size, input_size)
    augment     : if True apply random flip / rotation (should be True for train)
    max_pairs   : if given, subsample this many pairs randomly (for large pools)
    """

    def __init__(self, root: str | Path, split: str,
                 input_size: int = 224,
                 augment: bool = False,
                 max_pairs: int | None = None):
        self.root       = Path(root)
        self.split      = split
        self.input_size = input_size
        self.augment    = augment

        # --- load mu map from index.csv ---
        mu_map: dict[str, float] = {}
        with open(self.root / "index.csv") as f:
            for row in csv.DictReader(f):
                mu_map[row["filename"]] = float(row["mu"])

        # read mu range from manifest
        import json
        with open(self.root / "manifest.json") as f:
            manifest = json.load(f)
        self.mu_min = manifest["mu_range"][0]
        self.mu_max = manifest["mu_range"][1]
        self.mu_span = self.mu_max - self.mu_min

        # --- load split file names ---
        split_file = self.root / f"splits_{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(split_file)
        filenames: List[str] = [
            ln.strip() for ln in split_file.read_text().splitlines() if ln.strip()
        ]

        self.img_paths = [self.root / "images" / fn for fn in filenames]
        self.mu_values = [mu_map[fn] for fn in filenames]

        # --- enumerate all pairs ---
        n = len(filenames)
        all_pairs: List[Tuple[int, int]] = list(combinations(range(n), 2))
        if max_pairs is not None and max_pairs < len(all_pairs):
            rng = random.Random(0)
            all_pairs = rng.sample(all_pairs, max_pairs)
        self.pairs = all_pairs

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.pairs)

    def _process(self, path: Path) -> torch.Tensor:
        t = _load_float(path)                   # (1, H, W)  float32 in [0, 1]
        t = _resize(t, self.input_size)
        t = _to_3ch(t)                          # (3, S, S)
        return t

    def __getitem__(self, idx: int):
        i, j = self.pairs[idx]
        img_i = self._process(self.img_paths[i])
        img_j = self._process(self.img_paths[j])

        if self.augment:
            img_i, img_j = _augment_pair(img_i, img_j)

        mu_i, mu_j = self.mu_values[i], self.mu_values[j]
        c = abs(mu_i - mu_j) / self.mu_span         # ground truth ∈ [0, 1]

        return img_i, img_j, torch.tensor(c, dtype=torch.float32)
