"""
LSiM-style Siamese metric network for laminar channel-flow similarity.

Architecture
------------
BaseNetwork (shared weights)
    5-layer reduced AlexNet, ~0.62 M params.
    After every convolutional block: nn.BatchNorm2d.

    BatchNorm normalises across the batch (not within a single sample),
    so the relative amplitude differences between samples — which encode
    the viscosity — are preserved.  LayerNorm was removed because it
    normalises each sample independently, discarding the amplitude signal.

    Input  : (B, 3, 224, 224)
    Outputs: list of 5 feature tensors
        f1  (B, 32,  27, 27)
        f2  (B, 96,  13, 13)
        f3  (B, 192, 13, 13)
        f4  (B, 128, 13, 13)
        f5  (B, 128, 13, 13)

AggregationHead
    Per-layer squared abs difference → resize all to 13×13
    → concat along channel axis  (576, 13, 13)
    → Conv 3×3 (576→256) + ReLU
    → Conv 3×3 (256→64)  + ReLU
    → AdaptiveAvgPool2d(1)  → (64,)
    → Linear(64→1) + Softplus   (non-negative distance)

LSiMMetric
    Shared BaseNetwork + AggregationHead.
    forward(x1, x2) → scalar distance per batch item.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Base network
# ---------------------------------------------------------------------------

class BaseNetwork(nn.Module):
    """5-layer reduced AlexNet with BatchNorm2d after each conv block."""

    def __init__(self):
        super().__init__()

        # Block 1: (B,3,224,224) → conv → bn → relu → maxpool → (B,32,27,27)
        # conv: kernel=12, stride=4, pad=2  →  floor((224+4-12)/4)+1 = 55
        # pool: kernel=3,  stride=2         →  floor((55-3)/2)+1 = 27
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=12, stride=4, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )

        # Block 2: (B,32,27,27) → conv → bn → relu → maxpool → (B,96,13,13)
        # conv: kernel=5, stride=1, pad=2  → 27
        # pool: kernel=3, stride=2         → floor((27-3)/2)+1 = 13
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 96, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )

        # Block 3: (B,96,13,13) → (B,192,13,13)
        self.block3 = nn.Sequential(
            nn.Conv2d(96, 192, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
        )

        # Block 4: (B,192,13,13) → (B,128,13,13)
        self.block4 = nn.Sequential(
            nn.Conv2d(192, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

        # Block 5: (B,128,13,13) → (B,128,13,13)
        self.block5 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor):
        """Return list of 5 feature tensors."""
        f1 = self.block1(x)   # (B, 32,  27, 27)
        f2 = self.block2(f1)  # (B, 96,  13, 13)
        f3 = self.block3(f2)  # (B, 192, 13, 13)
        f4 = self.block4(f3)  # (B, 128, 13, 13)
        f5 = self.block5(f4)  # (B, 128, 13, 13)
        return [f1, f2, f3, f4, f5]


# ---------------------------------------------------------------------------
# Aggregation head
# ---------------------------------------------------------------------------

# Total channels after concat: 32 + 96 + 192 + 128 + 128 = 576
_CONCAT_CH = 576
_TARGET_HW = 13


class AggregationHead(nn.Module):
    """
    Takes a (B, 576, 13, 13) concatenated difference map and
    outputs a (B, 1) non-negative distance.
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(_CONCAT_CH, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Linear(64, 1)

    def forward(self, diff_cat: torch.Tensor) -> torch.Tensor:
        h = self.conv(diff_cat)                     # (B, 64, 13, 13)
        h = self.pool(h).flatten(1)                 # (B, 64)
        d = F.softplus(self.fc(h))                  # (B, 1)  non-negative
        return d


# ---------------------------------------------------------------------------
# Siamese metric
# ---------------------------------------------------------------------------

class LSiMMetric(nn.Module):
    """
    Siamese distance metric.
    forward(x1, x2) → (B,) predicted distances.
    """

    def __init__(self):
        super().__init__()
        self.base = BaseNetwork()
        self.head = AggregationHead()

    def _diff_concat(self, feats_a, feats_b) -> torch.Tensor:
        """Squared abs difference per layer, resize layer-1 to 13×13, concat."""
        diffs = []
        for fa, fb in zip(feats_a, feats_b):
            d = (fa - fb).pow(2)                    # (B, C, H, W)
            if d.shape[-2:] != (_TARGET_HW, _TARGET_HW):
                d = F.interpolate(d, size=(_TARGET_HW, _TARGET_HW),
                                  mode="bilinear", align_corners=False)
            diffs.append(d)
        return torch.cat(diffs, dim=1)              # (B, 576, 13, 13)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        x1, x2 : (B, 3, 224, 224)
        returns : (B,) distances
        """
        feats1 = self.base(x1)
        feats2 = self.base(x2)
        diff   = self._diff_concat(feats1, feats2)  # (B, 576, 13, 13)
        d      = self.head(diff)                    # (B, 1)
        return d.squeeze(1)                         # (B,)
