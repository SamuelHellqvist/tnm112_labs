"""Compare U-Net depths (and Lab vs RGB) using the finished runs in results/*/summary.json.

Run from lab03 (venv active):   python analyze_depth.py

Only runs with the baseline settings are used (unet, Adam, lr 1e-3, 20 epochs, 32 filters,
no weight decay, no schedule, no COCO), so depth and color mode are the only things that differ.
All errors are measured in RGB space, so Lab and RGB runs can be compared directly.
Writes results/depth_analysis.png and results/depth_analysis.csv.
"""
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import get_model

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
COLORS = {"lab": "tab:blue", "rgb": "tab:orange"}


def is_baseline_setup(r):
    return (r["model"] == "unet" and r["color"] in COLORS and r.get("filters", 32) == 32
            and r["optimizer"] == "adam" and r["lr"] == 0.001 and r["epochs"] == 20
            and r.get("schedule", "none") == "none" and r.get("coco_images", 0) == 0
            and r.get("weight_decay", 0) == 0)


def main():
    runs = []
    for f in sorted(RESULTS.glob("*/summary.json")):
        r = json.loads(f.read_text())
        if is_baseline_setup(r):
            runs.append({"name": r["name"], "color": r["color"], "depth": r.get("depth", 3), "seed": r["seed"],
                         "mae": r["val_rgb_mae"], "psnr": r["val_rgb_psnr_db"], "gray": r["gray_rgb_mae"]})
    if not runs:
        print("No matching runs found in results/. Train some first, e.g. python train.py --model unet --depth 2 --name unet_d2")
        return
    runs.sort(key=lambda x: (x["color"], x["depth"], x["seed"], x["name"]))

    print("Single runs (validation, RGB space):")
    print(f"  {'name':16s}{'color':>6s}{'depth':>6s}{'seed':>6s}{'MAE':>9s}{'PSNR dB':>9s}")
    for x in runs:
        print(f"  {x['name']:16s}{x['color']:>6s}{x['depth']:6d}{x['seed']:6d}{x['mae']:9.4f}{x['psnr']:9.2f}")

    colors = [c for c in COLORS if any(x["color"] == c for x in runs)]
    rows = []
    for c in colors:
        for d in sorted({x["depth"] for x in runs if x["color"] == c}):
            sel = [x for x in runs if x["color"] == c and x["depth"] == d]
            maes = [x["mae"] for x in sel]
            params = sum(p.numel() for p in get_model("unet", depth=d, out_ch=3 if c == "rgb" else 2).parameters()) / 1e6
            rows.append({"color": c, "depth": d, "runs": len(sel), "mae_mean": statistics.mean(maes),
                         "mae_min": min(maes), "mae_max": max(maes),
                         "psnr_mean": statistics.mean(x["psnr"] for x in sel), "params_M": params})

    print("\nPer color and depth:")
    print(f"  {'color':>5s}{'depth':>6s}{'runs':>6s}{'MAE mean':>10s}{'min':>9s}{'max':>9s}{'PSNR':>8s}{'params(M)':>11s}")
    for r in rows:
        print(f"  {r['color']:>5s}{r['depth']:6d}{r['runs']:6d}{r['mae_mean']:10.4f}{r['mae_min']:9.4f}"
              f"{r['mae_max']:9.4f}{r['psnr_mean']:8.2f}{r['params_M']:11.2f}")

    if len(colors) == 2:
        lab = {r["depth"]: r["mae_mean"] for r in rows if r["color"] == "lab"}
        rgb = {r["depth"]: r["mae_mean"] for r in rows if r["color"] == "rgb"}
        both = sorted(set(lab) & set(rgb))
        if both:
            print("\nLab vs RGB at the same depth (positive = RGB is worse):")
            print(f"  {'depth':>5s}{'Lab MAE':>10s}{'RGB MAE':>10s}{'difference':>12s}")
            for d in both:
                print(f"  {d:5d}{lab[d]:10.4f}{rgb[d]:10.4f}{rgb[d] - lab[d]:12.4f}")
    print("\nDifferences below about 0.001 in MAE are within the noise of a single run.")

    plt.figure(figsize=(6.5, 4.2))
    for c in colors:
        pts = [x for x in runs if x["color"] == c]
        means = [r for r in rows if r["color"] == c]
        plt.scatter([x["depth"] for x in pts], [x["mae"] for x in pts], alpha=0.5, color=COLORS[c])
        plt.plot([r["depth"] for r in means], [r["mae_mean"] for r in means], "o-", color=COLORS[c], label=f"{c} (mean)")
    plt.axhline(runs[0]["gray"], ls="--", color="gray", label="plain grayscale")
    plt.xticks(sorted({x["depth"] for x in runs}))
    plt.xlabel("U-Net depth (number of poolings)")
    plt.ylabel("validation RGB MAE (lower is better)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / "depth_analysis.png", dpi=100)
    plt.close()

    with open(RESULTS / "depth_analysis.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {RESULTS / 'depth_analysis.png'} and {RESULTS / 'depth_analysis.csv'}")


if __name__ == "__main__":
    main()
