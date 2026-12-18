"""What colors do the Library of Congress photos contain, all photos bundled together?

    python color_stats.py                      # all photos in data/loc_color
    python color_stats.py --split train        # only the training photos (needs splits.json)
    python color_stats.py --dir some/folder --size 96

Prints average color / saturation numbers and saves results/color_stats.png.
Only needs numpy, Pillow, scikit-image and matplotlib (no PyTorch).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage import color

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def list_images(folder, split):
    if split == "all":
        return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTENSIONS)
    with open("splits.json", encoding="utf-8") as f:
        names = json.load(f)[split]
    paths = [Path(folder) / n for n in names]
    return [p for p in paths if p.is_file()]


def load_small(path, size):
    """Load one photo as float RGB in [0, 1], shrunk so the short side is `size` (keeps it fast)."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BILINEAR)
    return np.asarray(img, dtype=np.float64) / 255.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="data/loc_color")
    p.add_argument("--split", default="all", choices=["all", "train", "val", "test"])
    p.add_argument("--size", type=int, default=64, help="short side in pixels the photos are shrunk to")
    p.add_argument("--out", default="results/color_stats.png")
    args = p.parse_args()

    paths = list_images(args.dir, args.split)
    if not paths:
        raise SystemExit(f"No images found in {args.dir} (split: {args.split}).")
    print(f"{len(paths)} photos ({args.split})")

    lab_sum = np.zeros(3)
    rgb_sum = np.zeros(3)
    n_pixels = 0
    hist_ab = np.zeros((128, 128))                 # a, b from -64 to 64 in 1-unit bins
    edges = np.arange(-64, 65)
    mean_image_sum = np.zeros((args.size, args.size, 3))
    hue_bins = np.zeros(36)                        # chroma-weighted, 10 degrees each
    chroma_all = []

    for i, path in enumerate(paths, 1):
        rgb = load_small(path, args.size)
        lab = color.rgb2lab(rgb)
        pix_lab = lab.reshape(-1, 3)
        pix_rgb = rgb.reshape(-1, 3)
        lab_sum += pix_lab.sum(axis=0)
        rgb_sum += pix_rgb.sum(axis=0)
        n_pixels += len(pix_lab)
        h, _, _ = np.histogram2d(pix_lab[:, 1], pix_lab[:, 2], bins=[edges, edges])
        hist_ab += h
        chroma = np.hypot(pix_lab[:, 1], pix_lab[:, 2])
        hue = (np.degrees(np.arctan2(pix_lab[:, 2], pix_lab[:, 1])) + 360) % 360
        hue_bins += np.bincount((hue // 10).astype(int) % 36, weights=chroma, minlength=36)
        chroma_all.append(chroma[:: max(1, len(chroma) // 2000)])   # small sample for statistics
        # average photo: center crop to a square so every photo has the same shape
        hh, ww = rgb.shape[:2]
        top, left = (hh - args.size) // 2, (ww - args.size) // 2
        mean_image_sum += rgb[top:top + args.size, left:left + args.size]
        if i % 100 == 0:
            print(f"  {i}/{len(paths)}")

    mean_lab = lab_sum / n_pixels
    mean_rgb = rgb_sum / n_pixels
    chroma_all = np.concatenate(chroma_all)
    stats = {
        "photos": len(paths),
        "mean_rgb_0_255": [round(float(v * 255), 1) for v in mean_rgb],
        "mean_L": round(float(mean_lab[0]), 2),
        "mean_a": round(float(mean_lab[1]), 2),
        "mean_b": round(float(mean_lab[2]), 2),
        "mean_chroma": round(float(chroma_all.mean()), 2),
        "median_chroma": round(float(np.median(chroma_all)), 2),
        "share_chroma_below_10": round(float((chroma_all < 10).mean()), 3),
        "share_chroma_below_20": round(float((chroma_all < 20).mean()), 3),
    }
    print(json.dumps(stats, indent=2))
    print("Chroma = distance from gray in the ab plane: 0 is gray, about 40+ is a vivid color.")

    # ---- figure -------------------------------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(10, 9))

    # 1: average photo and the single average color
    mean_img = mean_image_sum / len(paths)
    ax[0, 0].imshow(mean_img)
    ax[0, 0].add_patch(plt.Rectangle((0, 0), args.size * 0.3, args.size * 0.3, color=mean_rgb))
    ax[0, 0].set_title("Average of all photos\n(square = average color)")
    ax[0, 0].axis("off")

    # 2: where the pixels sit in the ab plane (the 'spectrum')
    ax[0, 1].imshow(np.log10(hist_ab.T + 1), origin="lower", extent=[-64, 64, -64, 64], cmap="magma")
    ax[0, 1].axhline(0, color="white", lw=0.5)
    ax[0, 1].axvline(0, color="white", lw=0.5)
    ax[0, 1].plot(mean_lab[1], mean_lab[2], "c+", ms=14, mew=2, label="average")
    ax[0, 1].set_xlabel("a  (green  to  red)")
    ax[0, 1].set_ylabel("b  (blue  to  yellow)")
    ax[0, 1].set_title("Color distribution in the ab plane\n(brightness = number of pixels, log scale)")
    ax[0, 1].legend(loc="upper left")

    # 3: hue histogram, bars coloured with the hue they show
    centers = np.arange(36) * 10 + 5
    bar_lab = np.stack([np.full(36, 65.0), 55 * np.cos(np.radians(centers)), 55 * np.sin(np.radians(centers))], axis=1)
    bar_rgb = color.lab2rgb(bar_lab[None, :, :])[0]
    ax[1, 0].bar(centers, hue_bins / hue_bins.sum() * 100, width=9, color=bar_rgb)
    ax[1, 0].set_xlabel("Hue angle in the ab plane (degrees)")
    ax[1, 0].set_ylabel("Share of all color (%)")
    ax[1, 0].set_title("Which hues occur? (weighted by chroma)")

    # 4: how colorful are the pixels
    ax[1, 1].hist(chroma_all, bins=60, color="#2a6fbb")
    ax[1, 1].axvline(chroma_all.mean(), color="k", ls="--", label=f"mean {chroma_all.mean():.1f}")
    ax[1, 1].set_xlabel("Chroma (0 = gray)")
    ax[1, 1].set_ylabel("Number of sampled pixels")
    ax[1, 1].set_title(f"How colorful? {stats['share_chroma_below_20'] * 100:.0f}% of pixels have chroma < 20")
    ax[1, 1].legend()

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    with open(out.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved {out} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
