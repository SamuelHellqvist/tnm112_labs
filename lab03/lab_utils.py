"""Conversion between RGB and the scaled Lab tensors the model works with.

Model input : L  in [-1, 1], shape (1, H, W)   (L / 50 - 1)
Model target: ab in [-1, 1], shape (2, H, W)   (ab / 110)
"""
import numpy as np
import torch
from skimage.color import lab2rgb, rgb2lab


def rgb_to_lab(img):
    """RGB tensor (3, H, W) with values in [0, 1]  ->  (L, ab) tensors, scaled to about [-1, 1]."""
    rgb = img.permute(1, 2, 0).numpy().astype("float64")   # (H, W, 3)
    lab = rgb2lab(rgb)                                     # L: 0..100, a/b: about -110..110
    L = torch.from_numpy(lab[..., 0:1] / 50.0 - 1.0).permute(2, 0, 1).float()
    ab = torch.from_numpy(lab[..., 1:] / 110.0).permute(2, 0, 1).float()
    return L, ab


def lab_to_rgb(L, ab):
    """(L, ab) tensors -> RGB numpy array with values in [0, 1].

    Accepts one sample, L (1, H, W) and ab (2, H, W)  -> returns (H, W, 3)
    or a batch,        L (B, 1, H, W) and ab (B, 2, H, W) -> returns (B, H, W, 3)
    Works on any device (xpu, cuda, cpu), because tensors are moved to the CPU first.
    """
    single = L.dim() == 3
    if single:
        L, ab = L.unsqueeze(0), ab.unsqueeze(0)
    L = (L.detach().cpu().float() + 1.0) * 50.0            # back to 0..100
    ab = ab.detach().cpu().float() * 110.0                 # back to about -110..110
    lab = torch.cat([L, ab], dim=1).permute(0, 2, 3, 1).numpy().astype("float64")
    rgb = np.stack([lab2rgb(x) for x in lab])              # lab2rgb clips to [0, 1]
    return rgb[0] if single else rgb
