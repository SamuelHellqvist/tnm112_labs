"""Make the train/val/test split and save it to splits.json.

Run once from lab03 (venv active):  python make_splits.py

The split is made from loc_color_urls.tsv (the full list of 900 photos), not from
the files on your disk. That way you and your partner get exactly the same split,
even if one of you is missing a few downloads.
"""
import json
import random
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
LIST_FILE = HERE / "loc_color_urls.tsv"
OUT_FILE = HERE / "splits.json"
IMAGE_DIR = HERE / "data" / "loc_color"

SEED = 42
TRAIN_FRACTION = 0.64
VAL_FRACTION = 0.18      # the test set gets whatever is left (0.18)


def filename_from_row(item_url, image_url):
    """Same file name that download_from_list.py gives the photo on disk."""
    item_id = item_url.rstrip("/").split("/")[-1]
    return f"{item_id}_{Path(urlparse(image_url).path).name}"


def main():
    names = []
    with open(LIST_FILE, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1].startswith("http"):
                names.append(filename_from_row(parts[0], parts[1]))

    names = sorted(set(names))              # sorted first, so the shuffle is reproducible
    random.Random(SEED).shuffle(names)

    n = len(names)
    n_train = round(TRAIN_FRACTION * n)
    n_val = round(VAL_FRACTION * n)
    splits = {
        "train": names[:n_train],
        "val": names[n_train:n_train + n_val],
        "test": names[n_train + n_val:],
    }

    # No photo may be in two splits.
    assert len(set(splits["train"]) | set(splits["val"]) | set(splits["test"])) == n

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump({"seed": SEED, **splits}, f, indent=2)

    print(f"{n} photos in the list -> {OUT_FILE.name}")
    for name, files in splits.items():
        on_disk = sum((IMAGE_DIR / x).exists() for x in files)
        print(f"  {name:5s}: {len(files):4d} photos ({on_disk} found in {IMAGE_DIR.name}/)")


if __name__ == "__main__":
    main()
