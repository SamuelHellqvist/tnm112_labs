"""End-to-end example: train on ALL Library of Congress training photos + 1000 streamed COCO pictures.

Run from lab03 (venv active):    python run_coco_example.py

Steps (each is a normal command you can also run by hand):
  1. check the setup (photos, split, GPU, 'datasets' package)
  2. stream 1000 colour COCO pictures once and save them to coco_1000.npy   (skipped if the file exists)
  3. python train.py ...   basic settings: U-Net, Lab, Adam, lr 1e-3, batch 16, 20 epochs
  4. python evaluate.py ...  validation and test numbers, plus a picture grid of best/worst test photos

"All LoC photos" means the whole LoC TRAINING split (576 photos). The validation and test photos
(162 each) stay out of training, otherwise there would be nothing left to evaluate on.

If you stop the script, run it again: finished steps are skipped or resumed (the cache file is kept).
Options:  --coco 1000   --epochs 20   --name unet_coco_1000
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(cmd):
    """Run a command in the lab03 folder and stop everything if it fails."""
    print("\n>>", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=HERE, check=True)


def preflight():
    ok = True
    try:
        from data import DATA_DIR, SPLITS_FILE, get_device
        n = len(list(Path(DATA_DIR).glob("*.jpg"))) if Path(DATA_DIR).is_dir() else 0
        print(f"LoC photos on disk : {n} (expected 900)")
        if n < 880:
            print("  -> run 'python download_from_list.py' first")
            ok = False
        print(f"splits.json        : {'found' if Path(SPLITS_FILE).is_file() else 'MISSING (run python make_splits.py)'}")
        ok = ok and Path(SPLITS_FILE).is_file()
        device = get_device()
        print(f"device             : {device}")
        if device.type == "cpu":
            print("  -> no GPU found, training would be very slow")
            ok = False
    except Exception as e:
        print("Could not import data.py:", e)
        return False
    try:
        import datasets  # noqa: F401
        print("'datasets' package : installed")
    except ImportError:
        print("'datasets' package : MISSING (pip install datasets)")
        ok = False
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--coco", type=int, default=1000, help="number of COCO colour pictures")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--name", default="unet_coco_1000")
    args = p.parse_args()
    py = sys.executable
    cache = HERE / f"coco_{args.coco}.npy"

    print("=== 1. Setup check ===")
    if not preflight():
        print("\nFix the points above and run again.")
        return

    print("\n=== 2. COCO pictures (streamed from Hugging Face, black-and-white ones removed) ===")
    if cache.is_file():
        print(f"Cache found ({cache.name}), no streaming needed.")
    else:
        print("Streaming once. This can take a while; progress is printed every 100 pictures.")
        run([py, "-c", f"from data import load_coco_subset; load_coco_subset({args.coco}, cache_path={str(cache)!r})"])

    print("\n=== 3. Training ===")
    run([py, "train.py", "--model", "unet", "--coco", args.coco, "--coco-cache", cache,
         "--loc-repeat", 1, "--epochs", args.epochs, "--name", args.name])

    print("\n=== 4. Evaluation (validation and test) ===")
    run([py, "evaluate.py", "--name", args.name])

    print("\n=== Summary ===")
    res = HERE / "results" / args.name
    val = json.loads((res / "summary.json").read_text())
    test = json.loads((res / "test_summary.json").read_text())["test"]
    print(f"Plain grayscale picture : RGB MAE {test['gray_rgb_mae']:.4f}   PSNR {test['gray_rgb_psnr_db']:.2f} dB  (test set)")
    print(f"This model, validation  : RGB MAE {val['val_rgb_mae']:.4f}   PSNR {val['val_rgb_psnr_db']:.2f} dB")
    print(f"This model, test        : RGB MAE {test['rgb_mae']:.4f}   PSNR {test['rgb_psnr_db']:.2f} dB")
    for ref in ("unet_d3", "unet"):
        ref_file = HERE / "results" / ref / "summary.json"
        if ref_file.is_file():
            r = json.loads(ref_file.read_text())
            diff = val["val_rgb_mae"] - r["val_rgb_mae"]
            print(f"Reference '{ref}' (LoC photos only), validation RGB MAE {r['val_rgb_mae']:.4f} "
                  f"-> with COCO: {diff:+.4f} ({'better' if diff < 0 else 'worse'}; differences below ~0.001 are noise)")
            break
    print(f"\nPictures and numbers: {res}")


if __name__ == "__main__":
    main()
