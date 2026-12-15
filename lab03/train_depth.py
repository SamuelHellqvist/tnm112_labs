"""Train a colorization model (grayscale L in, color out).

Run from lab03 with the venv active:
    python train.py --overfit                 # Sanity check on one batch.
    python train.py --model unet --epochs 20  # Baseline run (Lab, Adam).

Things to change and compare (use a different --name for each run):
    --color rgb                 Predict all three RGB channels instead of two Lab channels.
    --optimizer sgd --lr 0.01   Use SGD with momentum (--momentum 0.9).
    --optimizer adamw           Use AdamW with weight decay (--weight-decay 1e-4).
    --lr 3e-4                   Set the learning rate.
    --beta1 0.8                 Set Adam's momentum term (default: 0.9).
    --schedule cosine           Reduce the learning rate smoothly over the run.
    --epochs 40, --bs 8         Change the number of epochs or batch size.
    --model ae / plain          Try a different model architecture.
    --filters 32 --depth 2      Change U-Net/AE width and pooling depth.

Outputs (file names start with the run name):
    checkpoints/<name>_best.pt, <name>_last.pt
    results/<name>/ sample pictures, log.csv, loss.png, summary.json
"""

import argparse
import csv
import json
import math
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Draw to files only; do not open a window.
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from data import get_loaders
from lab_utils import lab_to_rgb
from model import get_model


warnings.filterwarnings("ignore", message=".negative Z values.")  # Harmless clipping notice.

HERE = Path(__file__).resolve().parent
CHECKPOINT_DIR = HERE / "checkpoints"
RESULTS_DIR = HERE / "results"


# ---------- Helpers ----------
def get_device():
    """Select Intel XPU first, then CUDA, and finally CPU."""
    if torch.xpu.is_available():
        device = torch.device("xpu")
        print(f"Using Intel XPU: {torch.xpu.get_device_name(0)}")
        return device
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA GPU: {torch.cuda.get_device_name(0)}")
        return device

    print("No supported GPU found; using CPU.")
    return torch.device("cpu")


def zeros_ab(L):
    """Return zero ab channels so L can be displayed as grayscale."""
    return torch.zeros(L.size(0), 2, L.size(2), L.size(3))


def to_rgb(L, out, color):
    """Convert a network output or target to RGB pictures in [0, 1]."""
    if color == "lab":
        return lab_to_rgb(L, out)  # Lab conversion requires the L channel.

    return (
        (out.detach().cpu().float().clamp(-1, 1) + 1) / 2
    ).permute(0, 2, 3, 1).numpy()


def make_optimizer(args, params):
    """Create the optimizer selected by the command-line arguments."""
    if args.optimizer == "adam":
        return torch.optim.Adam(
            params,
            lr=args.lr,
            betas=(args.beta1, 0.999),
            weight_decay=args.weight_decay,
        )
    if args.optimizer == "adamw":
        return torch.optim.AdamW(
            params,
            lr=args.lr,
            betas=(args.beta1, 0.999),
            weight_decay=args.weight_decay,
        )

    return torch.optim.SGD(
        params,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )


@torch.no_grad()
def evaluate(model, loader, device):
    """Return mean absolute error per output value over a loader."""
    model.eval()
    total, count = 0.0, 0

    for L, target in loader:
        L, target = L.to(device), target.to(device)
        total += (model(L) - target).abs().sum().item()
        count += target.numel()

    return total / count


def no_color_baseline(loader, color):
    """Return the error of predicting a plain grayscale picture."""
    total, count = 0.0, 0

    for L, target in loader:
        if color == "lab":
            # The baseline ab channels are all zero.
            total += target.abs().sum().item()
        else:
            gray = torch.from_numpy(lab_to_rgb(L, zeros_ab(L)))
            gray = gray.permute(0, 3, 1, 2).float() * 2 - 1
            total += (gray - target).abs().sum().item()
        count += target.numel()

    return total / count


def _summary(abs_sum, sq_sum, count):
    """Return mean absolute error and root mean squared error."""
    return {
        "mae": abs_sum / count,
        "rmse": math.sqrt(sq_sum / count),
    }
