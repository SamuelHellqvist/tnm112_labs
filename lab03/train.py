"""Train a colorization model (grayscale L in, color ab out).

Run from lab03 with the venv active:

    python train.py --overfit                  # 1. sanity check: loss must drop on ONE batch
    python train.py --model unet --epochs 20   # 2. real training
    python train.py --model ae --epochs 20     # 3. compare: no skip connections
    python train.py --model plain --epochs 20  #    compare: no downsampling at all

Outputs (names start with --name, default = model name):
    checkpoints/<name>_best.pt   weights with the lowest validation loss
    checkpoints/<name>_last.pt   weights after the last epoch
    results/<name>/              sample pictures, log.csv and loss.png
"""
import argparse
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # draw to files only, no windows
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from data import get_device, get_loaders
from lab_utils import lab_to_rgb
from model import get_model

HERE = Path(__file__).resolve().parent
CHECKPOINT_DIR = HERE / "checkpoints"
RESULTS_DIR = HERE / "results"


@torch.no_grad()
def evaluate(model, loader, device):
    """Mean absolute error per ab value over a whole loader (eval mode)."""
    model.eval()
    total, count = 0.0, 0
    for L, ab in loader:
        L, ab = L.to(device), ab.to(device)
        total += (model(L) - ab).abs().sum().item()
        count += ab.numel()
    return total / count


def zero_baseline(loader):
    """The error of predicting 'no color at all' (ab = 0). A useful model must beat this."""
    total, count = 0.0, 0
    for _, ab in loader:
        total += ab.abs().sum().item()
        count += ab.numel()
    return total / count


@torch.no_grad()
def save_samples(model, L, ab, device, path, n=6):
    """Picture grid: grayscale input | prediction | true colors."""
    model.eval()
    n = min(n, L.shape[0])
    L, ab = L[:n], ab[:n]
    pred = model(L.to(device)).cpu()
    rows = [
        ("input (L only)", lab_to_rgb(L, torch.zeros_like(ab))),
        ("prediction", lab_to_rgb(L, pred)),
        ("truth", lab_to_rgb(L, ab)),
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


def overfit_one_batch(model, optimizer, criterion, loader, device, steps=100):
    """Train on a single batch again and again. The loss must fall clearly; if not, something is broken."""
    L, ab = next(iter(loader))
    L, ab = L.to(device), ab.to(device)
    model.train()
    first = None
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        loss = criterion(model(L), ab)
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unet", choices=["plain", "ae", "unet"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--bs", type=int, default=16, help="batch size (lower it if you run out of GPU memory)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--name", default=None, help="run name, default = model name")
    p.add_argument("--sample-every", type=int, default=5, help="save sample pictures every N epochs")
    p.add_argument("--overfit", action="store_true", help="only run the one-batch sanity check")
    args = p.parse_args()
    name = args.name or args.model

    torch.manual_seed(args.seed)
    device = get_device()
    print(f"device: {device}   model: {args.model}   batch size: {args.bs}   lr: {args.lr}")

    train_loader, val_loader, _ = get_loaders(batch_size=args.bs)   # the test set stays untouched

    model = get_model(args.model).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.L1Loss()

    if args.overfit:
        print("Overfitting one batch ...")
        overfit_one_batch(model, optimizer, criterion, train_loader, device)
        return

    baseline = zero_baseline(val_loader)
    print(f"validation L1 if we predict no color (baseline): {baseline:.4f}")

    out_dir = RESULTS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    fixed_L, fixed_ab = next(iter(val_loader))      # same validation pictures every time

    history = []
    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        total, count = 0.0, 0
        for L, ab in train_loader:
            L, ab = L.to(device), ab.to(device)
            optimizer.zero_grad()
            loss = criterion(model(L), ab)
            loss.backward()
            optimizer.step()
            total += loss.item() * L.size(0)
            count += L.size(0)
        train_loss = total / count
        val_loss = evaluate(model, val_loader, device)
        history.append((epoch, train_loss, val_loss))

        mark = ""
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), CHECKPOINT_DIR / f"{name}_best.pt")
            mark = "  (best)"
        print(f"epoch {epoch:3d}/{args.epochs}  train {train_loss:.4f}  val {val_loss:.4f}  "
              f"{time.time() - start:.0f}s{mark}")

        if epoch == 1 or epoch % args.sample_every == 0 or epoch == args.epochs:
            save_samples(model, fixed_L, fixed_ab, device, out_dir / f"epoch{epoch:03d}.png")

    torch.save(model.state_dict(), CHECKPOINT_DIR / f"{name}_last.pt")

    with open(out_dir / "log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss"])
        writer.writerows(history)

    epochs = [h[0] for h in history]
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, [h[1] for h in history], label="train")
    plt.plot(epochs, [h[2] for h in history], label="validation")
    plt.axhline(baseline, color="gray", linestyle="--", label="no-color baseline")
    plt.xlabel("epoch")
    plt.ylabel("L1 loss (ab)")
    plt.title(name)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "loss.png", dpi=100)
    plt.close()

    gain = 100 * (baseline - best_val) / baseline
    print(f"Done. Best validation loss {best_val:.4f} vs baseline {baseline:.4f} ({gain:.1f}% lower).")
    print(f"Pictures, log and loss curve: {out_dir}")


# Required on Windows because of DataLoader worker processes.
if __name__ == "__main__":
    main()