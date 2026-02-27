#!/usr/bin/env python3
"""
Generate a flat pool of laminar Poiseuille channel-flow images.

Each image has one randomly sampled viscosity mu ~ Uniform(mu_min, mu_max).
The velocity profile is:  u(y) = (dpdx / (2*mu)) * y * (H - y)
with Gaussian noise added for variation.

Outputs
-------
<output_root>/
    images/
        img_0000.png
        img_0001.png
        ...
    index.csv           columns: filename, mu
    splits_train.txt    list of image filenames
    splits_val.txt      list of image filenames
    splits_test.txt     list of image filenames
    manifest.json       generation parameters
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------

def poiseuille_u(y: np.ndarray, H: float, dpdx: float, mu: float) -> np.ndarray:
    """u(y) = dpdx/(2*mu) * y*(H-y).  No-slip at y=0 and y=H."""
    return (dpdx / (2.0 * mu)) * y * (H - y)


def make_velocity_image(width: int, height: int, H: float, dpdx: float,
                        mu: float, noise_std: float, rng: np.random.Generator) -> np.ndarray:
    """Return (height, width) float32 velocity field."""
    y = np.linspace(0.0, H, height, dtype=np.float64)
    u = poiseuille_u(y, H, dpdx, mu)           # (height,)
    u = np.broadcast_to(u[:, None], (height, width)).copy()  # (height, width)
    if noise_std > 0.0:
        scale = float(np.max(u)) if np.max(u) > 0.0 else 1.0
        u += rng.standard_normal(u.shape) * noise_std * scale
    u = np.maximum(u, 0.0)                     # physical: non-negative streamwise velocity
    return u.astype(np.float32)


# ---------------------------------------------------------------------------
# Image encoding
# ---------------------------------------------------------------------------

def float_to_uint8_rgb(arr: np.ndarray, global_max: float) -> np.ndarray:
    """
    Normalise a 2-D float array by a GLOBAL maximum so that amplitude
    differences across images are preserved (brighter = faster = lower mu).
    global_max should be u_max at mu_min (the fastest possible flow).
    """
    if global_max <= 0:
        global_max = 1.0
    arr = arr / global_max                          # scale to [0, ~1]
    u8 = (arr * 255.0).clip(0, 255).astype(np.uint8)
    return np.stack([u8, u8, u8], axis=-1)          # (H, W, 3)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate flat-pool laminar channel-flow dataset for LSiM")
    p.add_argument("--num-images",     type=int,   default=200,
                   help="Total images to generate")
    p.add_argument("--image-size",     type=int,   nargs=2, default=[128, 128],
                   metavar=("W", "H"),
                   help="Output image width and height in pixels")
    p.add_argument("--mu-range",       type=float, nargs=2, default=[0.005, 0.05],
                   metavar=("MIN", "MAX"),
                   help="Viscosity range for uniform random sampling")
    p.add_argument("--noise-std",      type=float, default=0.03,
                   help="Gaussian noise amplitude (fraction of u_max)")
    p.add_argument("--dpdx",           type=float, default=1.0,
                   help="Pressure-gradient magnitude")
    p.add_argument("--channel-height", type=float, default=1.0,
                   help="Channel height H")
    p.add_argument("--seed",           type=int,   default=42,
                   help="RNG seed for reproducibility")
    p.add_argument("--output-root",    type=str,   default="./Data/ChannelLaminar",
                   help="Root output directory")
    p.add_argument("--train-frac",     type=float, default=0.7,
                   help="Fraction of images assigned to train split")
    p.add_argument("--val-frac",       type=float, default=0.15,
                   help="Fraction of images assigned to val split "
                        "(remainder goes to test)")
    p.add_argument("--dry-run",        action="store_true",
                   help="Print generation plan and exit without writing files")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    mu_min, mu_max = args.mu_range
    assert mu_min > 0 and mu_min < mu_max,              "--mu-range must satisfy 0 < min < max"
    assert 0.0 < args.train_frac < 1.0,                 "--train-frac must be in (0, 1)"
    assert 0.0 < args.val_frac < 1.0,                   "--val-frac must be in (0, 1)"
    assert args.train_frac + args.val_frac < 1.0,       "--train-frac + --val-frac must be < 1"
    assert 1 <= args.num_images,                        "--num-images must be >= 1"

    img_w, img_h = args.image_size

    n_train = max(1, round(args.train_frac * args.num_images))
    n_val   = max(1, round(args.val_frac   * args.num_images))
    n_test  = max(1, args.num_images - n_train - n_val)

    if args.dry_run:
        print("=== Dry run ===")
        print(f"  num_images    : {args.num_images}  "
              f"({n_train} train / {n_val} val / {n_test} test)")
        print(f"  image_size    : {img_w} x {img_h}")
        print(f"  mu_range      : [{mu_min}, {mu_max}]")
        print(f"  noise_std     : {args.noise_std}")
        print(f"  dpdx          : {args.dpdx}")
        print(f"  channel_height: {args.channel_height}")
        print(f"  seed          : {args.seed}")
        print(f"  output_root   : {args.output_root}")
        return

    root     = Path(args.output_root)
    img_dir  = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)

    # Global normalisation scale: u_max at mu_min (fastest possible flow).
    # u(y) = dpdx/(2*mu) * y*(H-y)  →  u_max = dpdx*H^2/(8*mu)
    global_u_max = args.dpdx * (args.channel_height ** 2) / (8.0 * mu_min)

    # Sample all mu values up front, then shuffle for the split
    all_mu = rng.uniform(mu_min, mu_max, size=args.num_images)

    records = []
    for idx in range(args.num_images):
        mu  = float(all_mu[idx])
        arr = make_velocity_image(img_w, img_h, args.channel_height,
                                  args.dpdx, mu, args.noise_std, rng)
        rgb = float_to_uint8_rgb(arr, global_u_max)
        fname = f"img_{idx:04d}.png"
        Image.fromarray(rgb).save(img_dir / fname)
        records.append({"filename": fname, "mu": mu})

    # Shuffle indices for split (reproducible via same seed object state)
    order = rng.permutation(args.num_images)
    train_files = [records[i]["filename"] for i in order[:n_train]]
    val_files   = [records[i]["filename"] for i in order[n_train:n_train + n_val]]
    test_files  = [records[i]["filename"] for i in order[n_train + n_val:]]

    # index.csv
    with open(root / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "mu"])
        writer.writeheader()
        writer.writerows(records)

    # splits
    (root / "splits_train.txt").write_text("\n".join(train_files) + "\n")
    (root / "splits_val.txt").write_text(  "\n".join(val_files)   + "\n")
    (root / "splits_test.txt").write_text( "\n".join(test_files)  + "\n")

    # manifest
    manifest = {
        "num_images"    : args.num_images,
        "n_train"       : n_train,
        "n_val"         : n_val,
        "n_test"        : n_test,
        "image_size"    : [img_w, img_h],
        "mu_range"      : [mu_min, mu_max],
        "noise_std"     : args.noise_std,
        "dpdx"          : args.dpdx,
        "channel_height": args.channel_height,
        "seed"          : args.seed,
        "global_u_max"  : global_u_max,
    }
    with open(root / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Generated {args.num_images} images  →  {root}")
    print(f"  train: {n_train}  |  val: {n_val}  |  test: {n_test}")
    print(f"  mu range: [{mu_min:.4f}, {mu_max:.4f}]")


if __name__ == "__main__":
    main()
