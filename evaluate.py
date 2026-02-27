#!/usr/bin/env python3
"""
Evaluate a trained LSiM checkpoint on the validation split.

Runs two evaluations on the chosen split (--split val|test):
  1. Normal   – no augmentation (standard pre-processing only)
  2. Augmented – random flips + 90° rotations applied to each pair

For each evaluation reports:

  Regression metrics
  ------------------
  • Spearman rank correlation  ρ  (predicted vs ground-truth distances)
  • Mean absolute error (MAE)

  Classification metrics  (enabled with --classify)
  -------------------------------------------------
  Pairs are labelled  "similar" (1)  if  c_gt < threshold,
  else "dissimilar" (0).  The model prediction is thresholded
  the same way.  Reports per-class precision / recall / F1
  and overall accuracy.
  The threshold can be set with --threshold (default 0.5, i.e.
  the mid-point of the [0,1] normalised viscosity distance).

Usage
-----
python evaluate.py --checkpoint ./checkpoints/lsim_epoch040.pt \\
                   --data-root  ./Data/ChannelLaminar

# Evaluate on held-out test split
python evaluate.py --checkpoint ./checkpoints/lsim_best.pt --split test

# With binary classification at a custom threshold
python evaluate.py --checkpoint ./checkpoints/lsim_best.pt \\
                   --split test --classify --threshold 0.3
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from dataset import LaminarPairDataset
from model import LSiMMetric


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate LSiM metric")
    p.add_argument("--checkpoint",  type=str, required=True,
                   help="Path to a .pt checkpoint file")
    p.add_argument("--data-root",   type=str, default="./Data/ChannelLaminar")
    p.add_argument("--split",       type=str, default="val",
                   choices=["val", "test"],
                   help="Which split to evaluate on (default: val)")
    p.add_argument("--input-size",  type=int, default=224)
    p.add_argument("--batch-size",  type=int, default=64)
    p.add_argument("--max-pairs",   type=int, default=None,
                   help="Cap number of pairs (default: all)")
    p.add_argument("--classify",    action="store_true",
                   help="Also run binary classification evaluation")
    p.add_argument("--threshold",   type=float, default=0.1,
                   help="Normalised distance threshold: pairs with c < threshold "
                        "are 'similar' (class 1), otherwise 'dissimilar' (class 0). "
                        "Applied to both ground truth and predictions. Default: 0.5")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------

def collect_predictions(model: LSiMMetric,
                        loader: DataLoader,
                        device: torch.device):
    """Return (pred_arr, gt_arr) as float64 numpy arrays."""
    all_pred: list[float] = []
    all_gt:   list[float] = []

    model.eval()
    with torch.no_grad():
        for img_i, img_j, c_gt in loader:
            img_i = img_i.to(device)
            img_j = img_j.to(device)
            pred  = model(img_i, img_j).cpu().numpy()
            all_pred.extend(pred.tolist())
            all_gt.extend(c_gt.numpy().tolist())

    return (np.array(all_pred, dtype=np.float64),
            np.array(all_gt,   dtype=np.float64))


# ---------------------------------------------------------------------------
# Metric printers
# ---------------------------------------------------------------------------

def print_regression(pred_arr: np.ndarray, gt_arr: np.ndarray,
                     label: str) -> None:
    rho, pval = spearmanr(gt_arr, pred_arr)
    mae       = float(np.mean(np.abs(pred_arr - gt_arr)))

    print(f"\n{'─'*52}")
    print(f"  Evaluation : {label}")
    print(f"  Pairs      : {len(gt_arr)}")
    print(f"  Spearman ρ : {rho:+.4f}  (p={pval:.3e})")
    print(f"  MAE        : {mae:.4f}")
    print(f"{'─'*52}")


def print_classification(pred_arr: np.ndarray, gt_arr: np.ndarray,
                         threshold: float) -> None:
    """
    Binary classification:
        label  1 = "similar"     → c  < threshold
        label  0 = "dissimilar"  → c >= threshold
    """
    gt_labels   = (gt_arr   < threshold).astype(int)
    pred_labels = (pred_arr < threshold).astype(int)

    # confusion matrix entries
    tp = int(np.sum((pred_labels == 1) & (gt_labels == 1)))
    fp = int(np.sum((pred_labels == 1) & (gt_labels == 0)))
    tn = int(np.sum((pred_labels == 0) & (gt_labels == 0)))
    fn = int(np.sum((pred_labels == 0) & (gt_labels == 1)))

    accuracy = (tp + tn) / max(tp + fp + tn + fn, 1)

    prec_sim  = tp / max(tp + fp, 1)
    rec_sim   = tp / max(tp + fn, 1)
    f1_sim    = 2 * prec_sim * rec_sim / max(prec_sim + rec_sim, 1e-9)

    prec_dis  = tn / max(tn + fn, 1)
    rec_dis   = tn / max(tn + fp, 1)
    f1_dis    = 2 * prec_dis * rec_dis / max(prec_dis + rec_dis, 1e-9)

    n_sim  = int(gt_labels.sum())
    n_dis  = len(gt_labels) - n_sim

    print(f"\n  Classification  (threshold = {threshold})")
    print(f"  GT  similar (c<{threshold}): {n_sim}  |  dissimilar: {n_dis}")
    print(f"  Accuracy       : {accuracy:.4f}")
    print(f"  ┌{'─'*38}┐")
    print(f"  │ {'Class':<14} {'Precision':>9} {'Recall':>8} {'F1':>7} │")
    print(f"  ├{'─'*38}┤")
    print(f"  │ {'Similar  (1)':<14} {prec_sim:9.4f} {rec_sim:8.4f} {f1_sim:7.4f} │")
    print(f"  │ {'Dissimilar(0)':<14} {prec_dis:9.4f} {rec_dis:8.4f} {f1_dis:7.4f} │")
    print(f"  └{'─'*38}┘")
    print(f"  Confusion matrix  (rows=GT, cols=Pred):")
    print(f"              Pred Sim  Pred Dis")
    print(f"  GT Sim        {tp:6d}    {fn:6d}")
    print(f"  GT Dis        {fp:6d}    {tn:6d}")
    print(f"{'─'*52}")


# ---------------------------------------------------------------------------
# Per-variant evaluation
# ---------------------------------------------------------------------------

def run_eval(model: LSiMMetric,
             loader: DataLoader,
             device: torch.device,
             label: str,
             classify: bool,
             threshold: float) -> None:
    pred_arr, gt_arr = collect_predictions(model, loader, device)
    print_regression(pred_arr, gt_arr, label)
    if classify:
        print_classification(pred_arr, gt_arr, threshold)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ----------------------------------------------------------------- model
    model = LSiMMetric().to(device)
    ckpt  = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded checkpoint : {args.checkpoint}  "
          f"(epoch {ckpt.get('epoch', '?')})")

    # -------------------------------------------------------------- datasets
    common = dict(
        root       = args.data_root,
        split      = args.split,
        input_size = args.input_size,
        max_pairs  = args.max_pairs,
    )

    ds_normal = LaminarPairDataset(**common, augment=False)
    ds_augm   = LaminarPairDataset(**common, augment=True)

    loader_normal = DataLoader(ds_normal, batch_size=args.batch_size,
                               shuffle=False, num_workers=2)
    loader_augm   = DataLoader(ds_augm,   batch_size=args.batch_size,
                               shuffle=False, num_workers=2)

    print(f"Split: {args.split}  |  Pairs: {len(ds_normal)}")
    if args.classify:
        print(f"Classification threshold: {args.threshold}")

    # ------------------------------------------------------------------ eval
    run_eval(model, loader_normal, device,
             label     = "Normal (no augmentation)",
             classify  = args.classify,
             threshold = args.threshold)

    run_eval(model, loader_augm, device,
             label     = "Augmented (random flip + rotation)",
             classify  = args.classify,
             threshold = args.threshold)


if __name__ == "__main__":
    main()
