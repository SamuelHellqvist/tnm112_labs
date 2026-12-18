"""Train a colorization model (grayscale L in, color out).

Run from lab03 with the venv active:

    python train.py --overfit                         # 1. sanity check on ONE batch
    python train.py --model unet --epochs 20          # 2. baseline run (Lab, Adam)

Things to change and compare (use a different --name for each run):

    --color rgb                    predict all 3 RGB channels instead of the 2 Lab color channels
    --optimizer sgd --lr 0.01      SGD with momentum (--momentum 0.9)
    --optimizer adamw --weight-decay 1e-4
    --lr 3e-4                      learning rate
    --beta1 0.8                    Adam's momentum term (default 0.9)
    --schedule cosine              lower the learning rate smoothly over the run
    --epochs 40, --bs 8, --model ae / plain
    --workers 2                    data loading processes (Colab/Linux; keep 0 on Windows)
    --filters 64 --depth 3         width and number of poolings of the unet/ae (plain: --filters = width)
    --init checkpoints/X_best.pt   start from saved weights (fine-tuning), use a lower --lr such as 1e-4

Extra training pictures from Hugging Face (MS COCO, streamed, black-and-white ones removed):

    --coco 2000                    add 2000 colour COCO pictures to the training set
    --loc-repeat 3                 show the Library of Congress photos 3x per epoch (bigger share)
    --coco-cache coco_2000.npy     optional: save the streamed pictures once, re-use in later runs
    --bw-threshold 6               how strict the black-and-white filter is

Outputs (file names start with the run name):
    checkpoints/<name>_best.pt, <name>_last.pt
    results/<name>/   sample pictures, log.csv, loss.png, summary.json
"""
import argparse
import csv
import json
import math
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # draw to files only, no windows
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from data import get_device, get_loaders
from lab_utils import lab_to_rgb
from model import get_model

warnings.filterwarnings("ignore", message=".*negative Z values.*")   # harmless clipping notice

HERE = Path(__file__).resolve().parent
CHECKPOINT_DIR = HERE / "checkpoints"
RESULTS_DIR = HERE / "results"


# ---------- helpers ----------

def zeros_ab(L):
    """ab = 0 means 'no color': combined with L it gives the grayscale picture."""
    return torch.zeros(L.size(0), 2, L.size(2), L.size(3))


def to_rgb(L, out, color):
    """Network output or target -> pictures (B, H, W, 3) with values in [0, 1]."""
    if color == "lab":
        return lab_to_rgb(L, out)                                # needs L as well
    return ((out.detach().cpu().float().clamp(-1, 1) + 1) / 2).permute(0, 2, 3, 1).numpy()


def make_optimizer(args, params):
    if args.optimizer == "adam":
        return torch.optim.Adam(params, lr=args.lr, betas=(args.beta1, 0.999), weight_decay=args.weight_decay)
    if args.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=args.lr, betas=(args.beta1, 0.999), weight_decay=args.weight_decay)
    return torch.optim.SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)


@torch.no_grad()
def evaluate(model, loader, device):
    """Mean absolute error per output value over a whole loader (eval mode)."""
    model.eval()
    total, count = 0.0, 0
    for L, target in loader:
        L, target = L.to(device), target.to(device)
        total += (model(L) - target).abs().sum().item()
        count += target.numel()
    return total / count


def no_color_baseline(loader, color):
    """Error of returning the plain grayscale picture, in the same units as the training loss."""
    total, count = 0.0, 0
    for L, target in loader:
        if color == "lab":
            total += target.abs().sum().item()                   # ab = 0 everywhere
        else:
            gray = torch.from_numpy(lab_to_rgb(L, zeros_ab(L))).permute(0, 3, 1, 2).float() * 2 - 1
            total += (gray - target).abs().sum().item()
        count += target.numel()
    return total / count


def _summary(abs_sum, sq_sum, count):
    return abs_sum / count, 10 * math.log10(1.0 / (sq_sum / count))     # MAE, PSNR in dB


@torch.no_grad()
def rgb_metrics(model, loader, device, color):
    """Error in RGB space (values 0..1). Comparable between Lab and RGB runs."""
    model.eval()
    abs_sum = sq_sum = 0.0
    count = 0
    for L, target in loader:
        pred = model(L.to(device)).cpu()
        diff = to_rgb(L, pred, color) - to_rgb(L, target, color)
        abs_sum += np.abs(diff).sum()
        sq_sum += (diff ** 2).sum()
        count += diff.size
    return _summary(abs_sum, sq_sum, count)


def gray_rgb_metrics(loader, color):
    """The same RGB-space error for the plain grayscale picture (no color)."""
    abs_sum = sq_sum = 0.0
    count = 0
    for L, target in loader:
        diff = lab_to_rgb(L, zeros_ab(L)) - to_rgb(L, target, color)
        abs_sum += np.abs(diff).sum()
        sq_sum += (diff ** 2).sum()
        count += diff.size
    return _summary(abs_sum, sq_sum, count)


@torch.no_grad()
def save_samples(model, L, target, device, path, color, n=6):
    """Picture grid: grayscale input | prediction | true colors."""
    model.eval()
    n = min(n, L.shape[0])
    L, target = L[:n], target[:n]
    pred = model(L.to(device)).cpu()
    rows = [
        ("input (L only)", lab_to_rgb(L, zeros_ab(L))),
        ("prediction", to_rgb(L, pred, color)),
        ("truth", to_rgb(L, target, color)),
    ]
    fig, axes = plt.subplots(3, n, figsize=(2 * n, 6.4), squeeze=False)
    for r, (title, images) in enumerate(rows):
        for c in range(n):
            axes[r, c].imshow(images[c])
            axes[r, c].axis("off")
        axes[r, 0].set_title(title, loc="left", fontsize=9)
    plt.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def build_model(args):
    """Create the model. --filters is the width (32 = default), --depth the number of poolings (ae/unet)."""
    out_ch = 3 if args.color == "rgb" else 2
    if args.model == "plain":
        return get_model("plain", out_ch=out_ch, width=args.filters)
    return get_model(args.model, out_ch=out_ch, base=args.filters, depth=args.depth)


def overfit_one_batch(model, optimizer, criterion, loader, device, steps=100):
    """Train on a single batch again and again. The loss must fall clearly; if not, something is broken."""
    L, target = next(iter(loader))
    L, target = L.to(device), target.to(device)
    model.train()
    first = None
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        loss = criterion(model(L), target)
        loss.backward()
        optimizer.step()
        if first is None:
            first = loss.item()
        if step == 1 or step % 10 == 0:
            print(f"  step {step:3d}  loss {loss.item():.4f}")
    final = loss.item()
    print(f"Loss went from {first:.4f} to {final:.4f}.")
    if final < 0.5 * first:
        print("OK: the model can learn. Now run a real training.")
    else:
        print("WARNING: the loss barely dropped. Check the data, the learning rate and the model before training.")


# ---------- main ----------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unet", choices=["plain", "ae", "unet"])
    p.add_argument("--color", default="lab", choices=["lab", "rgb"], help="predict ab (Lab) or all 3 RGB channels")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--bs", type=int, default=16, help="batch size (lower it if you run out of GPU memory)")
    p.add_argument("--optimizer", default="adam", choices=["adam", "adamw", "sgd"])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--momentum", type=float, default=0.9, help="SGD momentum")
    p.add_argument("--beta1", type=float, default=0.9, help="Adam/AdamW momentum term")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--loss", default="l1", choices=["l1", "l2", "huber"],
                   help="training loss: l1 (mean absolute error), l2 (mean squared error), huber (smooth L1, beta 0.1)")
    p.add_argument("--schedule", default="none", choices=["none", "cosine"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init", default=None, help="start from these saved weights (a .pt file) instead of a fresh model")
    p.add_argument("--filters", type=int, default=32, help="network width (channels in the first block)")
    p.add_argument("--depth", type=int, default=3, help="number of poolings in ae/unet (input size must be divisible by 2**depth)")
    p.add_argument("--workers", type=int, default=0, help="data loading processes (0 on Windows; try 2-4 on Colab/Linux)")
    p.add_argument("--coco", type=int, default=0, help="number of streamed COCO colour pictures to add to training (0 = none)")
    p.add_argument("--loc-repeat", type=int, default=1, help="repeat the LoC training photos this many times per epoch")
    p.add_argument("--coco-cache", default=None, help="optional .npy file to save/load the streamed COCO pictures")
    p.add_argument("--bw-threshold", type=float, default=6.0, help="colour spread below this counts as black and white")
    p.add_argument("--name", default=None, help="run name (default: model name, plus _rgb for RGB runs)")
    p.add_argument("--sample-every", type=int, default=5, help="save sample pictures every N epochs")
    p.add_argument("--overfit", action="store_true", help="only run the one-batch sanity check")
    args = p.parse_args()
    name = args.name or (args.model + ("_rgb" if args.color == "rgb" else "") + ("_coco" if args.coco else "") + ("" if args.loss == "l1" else "_" + args.loss))
    if args.overfit:
        args.coco = 0                        # the sanity check needs no extra data

    torch.manual_seed(args.seed)
    device = get_device()
    print(f"run: {name}   device: {device}   model: {args.model}   color: {args.color}   batch size: {args.bs}")
    print(f"optimizer: {args.optimizer}   lr: {args.lr}   weight decay: {args.weight_decay}   schedule: {args.schedule}")

    train_loader, val_loader, _ = get_loaders(          # the test set stays untouched
        batch_size=args.bs, num_workers=args.workers, color_space=args.color,
        coco_n=args.coco, coco_cache=args.coco_cache,
        bw_threshold=args.bw_threshold, loc_repeat=args.loc_repeat,
    )

    model = build_model(args).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device))
        print(f"started from saved weights: {args.init}")
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    optimizer = make_optimizer(args, model.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs) if args.schedule == "cosine" else None
    # Only the TRAINING loss changes. Validation loss (evaluate) and best-checkpoint choice stay L1,
    # so runs with different losses are compared on the same yardstick.
    criterion = {"l1": nn.L1Loss(), "l2": nn.MSELoss(), "huber": nn.SmoothL1Loss(beta=0.1)}[args.loss]

    if args.overfit:
        print("Overfitting one batch ...")
        overfit_one_batch(model, optimizer, criterion, train_loader, device)
        return

    baseline = no_color_baseline(val_loader, args.color)
    gray_mae, gray_psnr = gray_rgb_metrics(val_loader, args.color)
    print(f"validation loss of the plain grayscale picture (baseline): {baseline:.4f}")

    out_dir = RESULTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    fixed_L, fixed_target = next(iter(val_loader))      # same validation pictures every time

    history = []
    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        total, count = 0.0, 0
        for L, target in train_loader:
            L, target = L.to(device), target.to(device)
            optimizer.zero_grad()
            loss = criterion(model(L), target)
            loss.backward()
            optimizer.step()
            total += loss.item() * L.size(0)
            count += L.size(0)
        train_loss = total / count
        val_loss = evaluate(model, val_loader, device)
        history.append((epoch, train_loss, val_loss))
        lr_now = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()

        mark = ""
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), CHECKPOINT_DIR / f"{name}_best.pt")
            mark = "  (best)"
        print(f"epoch {epoch:3d}/{args.epochs}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"lr {lr_now:.1e}  {time.time() - start:.0f}s{mark}")

        if epoch == 1 or epoch % args.sample_every == 0 or epoch == args.epochs:
            save_samples(model, fixed_L, fixed_target, device, out_dir / f"epoch{epoch:03d}.png", args.color)

    torch.save(model.state_dict(), CHECKPOINT_DIR / f"{name}_last.pt")

    with open(out_dir / "log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss"])
        writer.writerows(history)

    plt.figure(figsize=(6, 4))
    plt.plot([h[0] for h in history], [h[1] for h in history], label="train")
    plt.plot([h[0] for h in history], [h[2] for h in history], label="validation")
    plt.axhline(baseline, color="gray", linestyle="--", label="grayscale baseline")
    plt.xlabel("epoch")
    plt.ylabel("L1 loss")
    plt.title(name)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "loss.png", dpi=100)
    plt.close()

    # Final numbers in RGB space with the best weights: the fair way to compare Lab and RGB runs.
    model.load_state_dict(torch.load(CHECKPOINT_DIR / f"{name}_best.pt", map_location=device))
    mae, psnr = rgb_metrics(model, val_loader, device, args.color)
    summary = {
        "name": name, "model": args.model, "color": args.color, "optimizer": args.optimizer,
        "lr": args.lr, "momentum": args.momentum, "beta1": args.beta1, "weight_decay": args.weight_decay,
        "loss": args.loss, "schedule": args.schedule, "epochs": args.epochs, "batch_size": args.bs, "seed": args.seed,
        "init": args.init, "filters": args.filters, "depth": args.depth, "coco_images": args.coco, "loc_repeat": args.loc_repeat, "train_images_per_epoch": len(train_loader.dataset),
        "best_val_loss": best_val, "baseline_loss": baseline,
        "val_rgb_mae": float(mae), "val_rgb_psnr_db": float(psnr),
        "gray_rgb_mae": float(gray_mae), "gray_rgb_psnr_db": float(gray_psnr),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Done. Best validation loss {best_val:.4f} vs grayscale baseline {baseline:.4f}.")
    print(f"RGB-space validation error: MAE {mae:.4f}, PSNR {psnr:.2f} dB   "
          f"(plain grayscale: MAE {gray_mae:.4f}, PSNR {gray_psnr:.2f} dB)")
    print(f"Pictures, log, loss curve and summary: {out_dir}")


# Required on Windows because of DataLoader worker processes.
if __name__ == "__main__":
    main()