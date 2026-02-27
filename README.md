# LSiM for Laminar Channel Flow

Reimplementation of the LSiM metric (Learning Similarity Metrics for Numerical Simulations) for **laminar Poiseuille channel flow**. The CNN takes pairs of velocity-field images and predicts a distance; ground truth is the normalised viscosity difference between the two flows.

---

## 1. Install requirements

Using a conda environment named `flow`:

```bash
conda activate flow
cd /path/to/flow_metric
pip install -r requirements.txt
```

Requirements: `numpy`, `Pillow`, `torch`, `torchvision`, `scipy`, `tqdm`, `matplotlib`.  
For GPU training, install a CUDA-enabled PyTorch build (see [pytorch.org](https://pytorch.org)).

---

## 2. Generate data

Generate a flat pool of velocity-field images (one random viscosity per image) and train/val/test splits:

```bash
python generate_lsim_laminar_dataset.py --output-root ./Data/ChannelLaminar
```

**Useful options:**

| Option | Default | Description |
|--------|--------|-------------|
| `--num-images` | 200 | Total images (train + val + test) |
| `--image-size W H` | 128 128 | Image resolution |
| `--mu-range MIN MAX` | 0.005 0.05 | Viscosity range for random sampling |
| `--train-frac` | 0.7 | Fraction of images for train |
| `--val-frac` | 0.15 | Fraction for val (rest = test) |
| `--output-root` | ./Data/ChannelLaminar | Output directory |
| `--dry-run` | — | Print plan only, do not write files |

**Example (larger dataset):**

```bash
python generate_lsim_laminar_dataset.py \
  --num-images 2000 \
  --output-root ./Data/ChannelLaminar \
  --seed 42
```

Output layout: `Data/ChannelLaminar/images/`, `index.csv`, `splits_train.txt`, `splits_val.txt`, `splits_test.txt`, `manifest.json`.

---

## 3. Train

Train the Siamese metric (MSE loss on pairwise distances). Train and val loss are printed each epoch; a loss curve is saved at the end.

```bash
python train.py --data-root ./Data/ChannelLaminar
```

**Useful options:**

| Option | Default | Description |
|--------|--------|-------------|
| `--data-root` | ./Data/ChannelLaminar | Path to generated dataset |
| `--epochs` | 40 | Number of epochs |
| `--batch-size` | 32 | Batch size |
| `--lr` | 1e-4 | Learning rate (Adam) |
| `--checkpoint-dir` | ./checkpoints | Where to save `.pt` checkpoints |
| `--save-every` | 10 | Save checkpoint every N epochs |
| `--seed` | 0 | Random seed |

**Example:**

```bash
python train.py \
  --data-root ./Data/ChannelLaminar \
  --epochs 40 \
  --batch-size 32 \
  --checkpoint-dir ./checkpoints
```

Checkpoints: `lsim_best.pt` (best val loss) and `lsim_epochNNN.pt`.  
After training, `checkpoints/loss_curve.png` shows train and val loss in one diagram.

---

## 4. Evaluate

Run the trained model on the val or test split. Reports **Spearman ρ** and **MAE**; optionally **classification** metrics (similar vs dissimilar pairs at a threshold).

```bash
python evaluate.py --checkpoint ./checkpoints/lsim_best.pt --data-root ./Data/ChannelLaminar
```

**Useful options:**

| Option | Default | Description |
|--------|--------|-------------|
| `--checkpoint` | *(required)* | Path to `.pt` checkpoint |
| `--data-root` | ./Data/ChannelLaminar | Dataset root |
| `--split` | val | `val` or `test` |
| `--classify` | — | Add binary classification metrics |
| `--threshold` | 0.1 | Similar if normalised distance &lt; threshold |

**Examples:**

```bash
# Regression only on validation split
python evaluate.py --checkpoint ./checkpoints/lsim_best.pt --split val

# Regression + classification on test split
python evaluate.py --checkpoint ./checkpoints/lsim_best.pt --split test --classify --threshold 0.2
```

Evaluation runs twice per split: once with **normal** preprocessing and once with **augmented** (random flips + 90° rotations), and reports metrics for both.
