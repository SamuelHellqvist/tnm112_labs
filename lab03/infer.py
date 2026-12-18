"""Colorize real black-and-white photos with a trained model.

Run from lab03 (venv active):

    python infer.py --name unet_40ep --image path\\to\\photo.jpg
    python infer.py --name unet_40ep --image path\\to\\folder_with_photos

Results go to results/<name>/infer/:
    <photo>_colorized.png       the colorized picture
    <photo>_side_by_side.png    original | colorized

There is no ground truth for old black-and-white photos, so the result can only be judged by eye.

How it works: the photo is shrunk to the size the model was trained on (short side 256 px), the
model predicts the color channels there, and these are enlarged and combined with the sharp
full-size brightness channel of the original photo.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data import get_device
from lab_utils import lab_to_rgb, rgb_to_lab
from model import get_model

warnings.filterwarnings("ignore", message=".*negative Z values.*")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

HERE = Path(__file__).resolve().parent
CHECKPOINT_DIR = HERE / "checkpoints"
RESULTS_DIR = HERE / "results"


def build_model(cfg):
    """Rebuild the model exactly as it was trained (older summaries have no filters/depth: 32 and 3)."""
    out_ch = 3 if cfg["color"] == "rgb" else 2
    filters = cfg.get("filters", 32)
    if cfg["model"] == "plain":
        return get_model("plain", out_ch=out_ch, width=filters)
    return get_model(cfg["model"], out_ch=out_ch, base=filters, depth=cfg.get("depth", 3))


def gray_to_L(gray):
    """PIL grayscale picture -> L channel tensor (1, H, W) in [-1, 1], like in training."""
    g = torch.from_numpy(np.asarray(gray, dtype=np.float32) / 255.0)    # (H, W)
    L, _ = rgb_to_lab(g.unsqueeze(0).repeat(3, 1, 1))                   # gray = R, G, B equal
    return L


@torch.no_grad()
def colorize(model, cfg, image, device, work_size=256, max_side=1024):
    """Returns (grayscale picture as PIL, colorized picture as uint8 array (H, W, 3))."""
    gray = image.convert("L")
    w, h = gray.size
    scale = min(1.0, max_side / max(w, h))                               # keep the output a reasonable size
    full = gray.resize((round(w * scale), round(h * scale)), Image.LANCZOS) if scale < 1 else gray
    fw, fh = full.size

    # Working size: short side = work_size, both sides a multiple of what the network needs.
    multiple = 1 if cfg["model"] == "plain" else 2 ** cfg.get("depth", 3)
    s = work_size / min(fw, fh)
    ww = max(multiple, int(round(fw * s / multiple)) * multiple)
    wh = max(multiple, int(round(fh * s / multiple)) * multiple)
    small = full.resize((ww, wh), Image.LANCZOS)

    model.eval()
    out = model(gray_to_L(small).unsqueeze(0).to(device)).cpu()          # (1, C, wh, ww)
    out = F.interpolate(out, size=(fh, fw), mode="bilinear", align_corners=False)[0]

    if cfg["color"] == "lab":
        rgb = lab_to_rgb(gray_to_L(full), out)                           # sharp original L + predicted ab
    else:
        rgb = ((out.clamp(-1, 1) + 1) / 2).permute(1, 2, 0).numpy()
    return full, (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, help="trained run, e.g. unet_40ep")
    p.add_argument("--image", required=True, help="a photo or a folder of photos")
    p.add_argument("--which", default="best", choices=["best", "last"])
    p.add_argument("--work-size", type=int, default=256, help="short side the model works at (it was trained at 256)")
    p.add_argument("--max-side", type=int, default=1024, help="longest side of the output picture")
    args = p.parse_args()

    import json
    summary = RESULTS_DIR / args.name / "summary.json"
    if not summary.is_file():
        raise SystemExit(f"{summary} not found. --name is the run name (for example unet_coco_1000), "
                         "without '_best'. Existing runs: "
                         + ", ".join(sorted(d.name for d in RESULTS_DIR.iterdir() if (d / 'summary.json').is_file())))
    cfg = json.loads(summary.read_text())
    device = get_device()
    model = build_model(cfg).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_DIR / f"{args.name}_{args.which}.pt", map_location=device))
    print(f"Model '{args.name}' ({cfg['model']}, {cfg['color']}) on {device}")

    src = Path(args.image)
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in EXTENSIONS) if src.is_dir() else [src]
    if not files:
        raise SystemExit(f"No pictures found in {src}")

    out_dir = RESULTS_DIR / args.name / "infer"
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        full, rgb = colorize(model, cfg, Image.open(f), device, args.work_size, args.max_side)
        colored = Image.fromarray(rgb)
        both = Image.new("RGB", (full.width * 2, full.height))
        both.paste(full.convert("RGB"), (0, 0))
        both.paste(colored, (full.width, 0))
        colored.save(out_dir / f"{f.stem}_colorized.png")
        both.save(out_dir / f"{f.stem}_side_by_side.png")
        print(f"  {f.name} -> {out_dir / (f.stem + '_side_by_side.png')}")
    print("Done.")


if __name__ == "__main__":
    main()
