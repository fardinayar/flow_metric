#!/usr/bin/env python3
#!/usr/bin/env python3
"""
Train the LSiM Siamese metric on laminar channel-flow pair distances.

Loss   : MSE( predicted_distance, |mu_i - mu_j| / (mu_max - mu_min) )
Optim  : Adam, lr=1e-5
Epochs : 40  (configurable)
Batch  : 32  (configurable)

Prints train loss and val loss every epoch.

Usage
-----
python train.py --data-root ./Data/ChannelLaminar
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

try:
    from tqdm import tqdm
    _TQDM = True
except ImportError:
    _TQDM = False

from dataset import LaminarPairDataset
from model import LSiMMetric


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train LSiM metric on channel-flow data")
    p.add_argument("--data-root",      type=str,   default="./Data/ChannelLaminar")
    p.add_argument("--input-size",     type=int,   default=224,
                   help="Images resized to this square resolution")
    p.add_argument("--epochs",         type=int,   default=40)
    p.add_argument("--batch-size",     type=int,   default=32)
    p.add_argument("--lr",             type=float, default=1e-4)
    p.add_argument("--max-pairs",      type=int,   default=None,
                   help="Cap the number of training pairs (default: all pairs)")
    p.add_argument("--checkpoint-dir", type=str,   default="./checkpoints")
    p.add_argument("--save-every",     type=int,   default=10,
                   help="Save a checkpoint every N epochs")
    p.add_argument("--seed",           type=int,   default=0)
    return p.parse_args()


# ---------------------------------------------------------------------------

def run_one_epoch(model, loader, criterion, device, optimizer=None):
    """Train (if optimizer given) or eval one pass. Returns avg loss."""
    training = optimizer is not None
    model.train() if training else model.eval()
    total_loss = 0.0
    n = 0
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        iterable = loader
        if _TQDM and training:
            iterable = tqdm(loader, desc="  batches", ncols=80,
                            mininterval=0.5, file=sys.stdout, leave=False)
        for img_i, img_j, c_gt in iterable:
            img_i = img_i.to(device)
            img_j = img_j.to(device)
            c_gt  = c_gt.to(device)
            if training:
                optimizer.zero_grad()
            pred = model(img_i, img_j)
            loss = criterion(pred, c_gt)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * img_i.size(0)
            n += img_i.size(0)
    return total_loss / max(n, 1)


# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    num_workers = min(4, os.cpu_count() or 1)

    # ------------------------------------------------------------------ data
    train_ds = LaminarPairDataset(
        root       = args.data_root,
        split      = "train",
        input_size = args.input_size,
        augment    = True,
        max_pairs  = args.max_pairs,
    )
    val_ds = LaminarPairDataset(
        root       = args.data_root,
        split      = "val",
        input_size = args.input_size,
        augment    = False,
        max_pairs  = args.max_pairs,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  num_workers=num_workers,
                              pin_memory=device.type == "cuda")
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=num_workers,
                              pin_memory=device.type == "cuda")

    print(f"Train pairs: {len(train_ds)}  |  Val pairs: {len(val_ds)}")

    # ----------------------------------------------------------------- model
    model     = LSiMMetric().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    epochs_hist: list[int] = []
    train_hist: list[float] = []
    val_hist:   list[float] = []

    # --------------------------------------------------------------- training
    print(f"\n{'Epoch':>6}  {'Train Loss':>12}  {'Val Loss':>10}  {'Best':>5}")
    print("─" * 42)

    for epoch in range(1, args.epochs + 1):
        train_loss = run_one_epoch(model, train_loader, criterion, device,
                                   optimizer=optimizer)
        val_loss   = run_one_epoch(model, val_loader,   criterion, device)

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        marker = " ✓" if is_best else ""
        print(f"{epoch:>6d}  {train_loss:>12.6f}  {val_loss:>10.6f}{marker}")
        sys.stdout.flush()

        epochs_hist.append(epoch)
        train_hist.append(train_loss)
        val_hist.append(val_loss)

        save_now = (epoch % args.save_every == 0) or (epoch == args.epochs) or is_best
        if save_now:
            tag = "best" if is_best else f"epoch{epoch:03d}"
            ckpt_path = ckpt_dir / f"lsim_{tag}.pt"
            torch.save({
                "epoch"               : epoch,
                "model_state_dict"    : model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss"          : train_loss,
                "val_loss"            : val_loss,
            }, ckpt_path)
            print(f"         → saved {ckpt_path}")

    print("─" * 42)
    print(f"Training complete.  Best val loss: {best_val_loss:.6f}")

    # ------------------------------------------------------------- loss plot
    try:
        if epochs_hist:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(epochs_hist, train_hist, "-o", label="train", linewidth=1.5, markersize=3)
            ax.plot(epochs_hist, val_hist,   "-o", label="val",   linewidth=1.5, markersize=3)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("MSE loss")
            ax.set_title("Train / Val loss")
            ax.grid(True, linestyle="--", alpha=0.3)
            ax.legend()
            fig.tight_layout()
            out_path = ckpt_dir / "loss_curve.png"
            fig.savefig(out_path, dpi=150)
            plt.close(fig)
            print(f"Saved loss curve to {out_path}")
    except Exception as e:  # plotting should never crash training
        print(f"Warning: could not save loss plot: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
