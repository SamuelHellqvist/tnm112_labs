"""Round-trip check: RGB -> Lab -> RGB should give back the same picture.

Run from lab03 (venv active):  python check_lab.py
Shows three pictures: original | L only (the grayscale input) | rebuilt from L + ab
"""
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from torchvision import transforms

from data import DATA_DIR, EXTENSIONS, IMAGE_SIZE
from lab_utils import lab_to_rgb, rgb_to_lab

# No randomness here, so we can compare against the original.
plain = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
])


def main():
    files = sorted(p for p in Path(DATA_DIR).iterdir() if p.suffix.lower() in EXTENSIONS)
    img = plain(Image.open(files[0]).convert("RGB"))      # (3, 256, 256), values in [0, 1]

    L, ab = rgb_to_lab(img)
    print("L :", tuple(L.shape), "range", round(L.min().item(), 3), "to", round(L.max().item(), 3))
    print("ab:", tuple(ab.shape), "range", round(ab.min().item(), 3), "to", round(ab.max().item(), 3))

    rebuilt = lab_to_rgb(L, ab)                           # (256, 256, 3)
    gray = lab_to_rgb(L, torch.zeros_like(ab))            # ab = 0 means no color -> grayscale
    original = img.permute(1, 2, 0).numpy()

    error = abs(rebuilt - original).max()
    print("Largest difference, original vs rebuilt:", float(error), "(should be below 0.001)")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, im, title in zip(axes, [original, gray, rebuilt], ["original", "L only (input)", "rebuilt from L + ab"]):
        ax.imshow(im)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()

    out = Path(__file__).resolve().parent / "results"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "lab_check.png", dpi=100)
    plt.show()


if __name__ == "__main__":
    main()
