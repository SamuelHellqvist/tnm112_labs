import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import transforms

from io import BytesIO
from datasets.utils.file_utils import xopen

from lab_utils import rgb_to_lab

IMAGE_SIZE = 256
BATCH_SIZE = 32
NUM_WORKERS = 0  # 0 is the safe setting on Windows (no extra worker processes)

# Paths are built from this file's location, so they work from any terminal folder.
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data" / "loc_color"   # the photos, directly in this folder
SPLITS_FILE = HERE / "splits.json"       # made by make_splits.py

EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Extra training pictures, streamed from Hugging Face (nothing is saved unless you ask for a cache file).
COCO_REPO = "datasets-maintainers/test_many_zip_with_images_MSCOCO_zip"
BW_THRESHOLD = 6.0   # pictures with an average colour spread below this (0-255 scale) count as black and white


def get_device():
    """Intel GPU (xpu) if available, otherwise NVIDIA (cuda), otherwise CPU."""
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# Training: random crop and flip, so the model sees a slightly different picture each epoch.
train_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),                    # short side -> 256 px
    transforms.RandomCrop((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),                            # (3, 256, 256), values in [0, 1]
])

# Validation and test: no randomness, so results are the same every time.
eval_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.CenterCrop((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])


def to_example(image, color_space):
    """RGB tensor (3, H, W) in [0, 1] -> (L, target).

    color_space="lab": target = ab, the 2 color channels
    color_space="rgb": target = the RGB picture scaled to [-1, 1], 3 channels
    """
    L, ab = rgb_to_lab(image)                    # same grayscale input in both modes
    if color_space == "lab":
        return L, ab                             # (1, H, W), (2, H, W)
    return L, image * 2.0 - 1.0                  # (1, H, W), (3, H, W)


class FlatImageDataset(Dataset):
    """The photos in `filenames`, taken from one folder.

    torchvision's ImageFolder needs one sub-folder per class, and our photos have
    no classes, so we list the files ourselves. Names that are not on this
    computer (a few downloads may be missing) are skipped.

    Each item is (L, target), see to_example().
    """

    def __init__(self, filenames, root, transform=None, color_space="lab"):
        if color_space not in ("lab", "rgb"):
            raise ValueError("color_space must be 'lab' or 'rgb'")
        self.color_space = color_space
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(
                f"Image folder not found: {root}\n"
                "Run 'python download_from_list.py' from the lab03 folder first."
            )
        self.files = [root / name for name in filenames if (root / name).exists()]
        skipped = len(filenames) - len(self.files)
        if skipped:
            print(f"  note: {skipped} of {len(filenames)} files not found in {root.name}/, skipped")
        if not self.files:
            raise FileNotFoundError(f"None of the {len(filenames)} listed images found in {root}")
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        image = Image.open(self.files[idx]).convert("RGB")  # always 3 channels
        if self.transform is not None:
            image = self.transform(image)
        return to_example(image, self.color_space)


class ArrayImageDataset(Dataset):
    """Pictures kept in memory as one uint8 array of shape (N, H, W, 3). Random flip when train=True."""

    def __init__(self, array, train=True, color_space="lab"):
        self.array = array
        self.train = train
        self.color_space = color_space

    def __len__(self):
        return len(self.array)

    def __getitem__(self, idx):
        image = torch.from_numpy(self.array[idx]).permute(2, 0, 1).float() / 255.0
        if self.train and torch.rand(1).item() < 0.5:
            image = image.flip(-1)                           # mirror left-right
        return to_example(image, self.color_space)


# ---------- extra training data from Hugging Face (MS COCO) ----------

def is_grayscale(img, threshold=BW_THRESHOLD):
    """True for black-and-white pictures: gray modes, or R, G and B almost identical everywhere."""
    if img.mode in ("L", "LA", "1", "I;16"):
        return True
    small = np.asarray(img.convert("RGB").resize((64, 64)), dtype=np.int16)
    spread = (small.max(axis=2) - small.min(axis=2)).mean()   # 0 = perfectly gray
    return spread < threshold



def load_coco_subset(n, size=IMAGE_SIZE, bw_threshold=BW_THRESHOLD,
                     cache_path=None, seed=42):
    """Stream colour images from Hugging Face COCO.

    Images are read directly from the remote ZIP archive.
    Returns a uint8 array of shape (n, size, size, 3).
    """

    if cache_path and Path(cache_path).is_file():
        array = np.load(cache_path)

        if len(array) >= n:
            print(f"COCO: loaded {n} of {len(array)} cached pictures")
            return array[:n]

        print(f"COCO: cache has only {len(array)} pictures; streaming instead")

    from datasets import load_dataset

    print(f"COCO: streaming {n} colour pictures from Hugging Face ...")

    stream = load_dataset(
        COCO_REPO,
        split="train",
        streaming=True,
    ).decode(False)

    stream = stream.shuffle(seed=seed, buffer_size=1000)

    resize = transforms.Resize(size)
    crop = transforms.CenterCrop((size, size))

    kept = []
    seen = 0
    n_gray = 0
    n_bad = 0

    for example in stream:
        image_data = example["image"]
        path = image_data["path"]

        # The path contains both the image path and ZIP archive.
        # Extract the internal path to identify actual images.
        image_path = path.split("::", 1)[0]

        # Ignore metadata and other non-image files.
        if not image_path.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        seen += 1

        try:
            # Read image directly from the remote ZIP archive.
            with xopen(path, "rb") as file:
                image_bytes = file.read()

            # Decode image manually.
            with Image.open(BytesIO(image_bytes)) as source:
                source.load()
                img = source.convert("RGB")

            # Remove black-and-white images.
            if is_grayscale(img, bw_threshold):
                n_gray += 1
                continue

            # Resize and crop to the training dimensions.
            img = crop(resize(img))

            kept.append(
                np.asarray(img, dtype=np.uint8)
            )

        except Exception as error:
            n_bad += 1

            if n_bad <= 5:
                print(f"  Warning: unreadable image: {error}")

            continue

        if len(kept) % 100 == 0:
            print(
                f"  kept {len(kept)}/{n} "
                f"(seen {seen}, grayscale skipped {n_gray})"
            )

        if len(kept) >= n:
            break

    if not kept:
        raise RuntimeError(
            "No COCO images could be loaded. "
            "Check the Hugging Face connection and dataset."
        )

    array = np.stack(kept)

    print(
        f"COCO: kept {len(array)} colour images, "
        f"skipped {n_gray} grayscale and {n_bad} unreadable "
        f"(of {seen} images examined)"
    )

    if len(array) < n:
        print(f"Warning: requested {n} images, but only found {len(array)}.")

    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, array)
        print(f"COCO: saved cache to {cache_path}")

    return array



def get_loaders(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, color_space="lab",
                coco_n=0, coco_cache=None, bw_threshold=BW_THRESHOLD, loc_repeat=1):
    """Returns train_loader, val_loader, test_loader built from splits.json.

    coco_n > 0 adds that many streamed colour COCO pictures to the TRAINING set only.
    loc_repeat repeats the Library of Congress training photos that many times per epoch,
    so they keep a larger share of the mix. Validation and test are always LoC photos only.
    """
    if not SPLITS_FILE.is_file():
        raise FileNotFoundError(f"{SPLITS_FILE.name} not found. Run 'python make_splits.py' first.")
    with open(SPLITS_FILE, encoding="utf-8") as f:
        splits = json.load(f)

    loaders = {}
    for name in ("train", "val", "test"):
        is_train = name == "train"
        dataset = FlatImageDataset(
            splits[name], DATA_DIR, train_transform if is_train else eval_transform,
            color_space=color_space,
        )
        print(f"{name:5s}: {len(dataset)} images")
        if is_train and coco_n > 0:
            coco = ArrayImageDataset(
                load_coco_subset(coco_n, bw_threshold=bw_threshold, cache_path=coco_cache),
                train=True, color_space=color_space,
            )
            dataset = ConcatDataset([dataset] * loc_repeat + [coco])
            print(f"train (mixed): {len(dataset)} per epoch = {len(dataset) - len(coco)} LoC "
                  f"({loc_repeat}x) + {len(coco)} COCO")
        loaders[name] = DataLoader(
            dataset, batch_size=batch_size, shuffle=is_train, num_workers=num_workers
        )
    return loaders["train"], loaders["val"], loaders["test"]


def main():
    device = get_device()
    print("Using device:", device)

    train_loader, val_loader, test_loader = get_loaders()
    print("Batches per epoch (train):", len(train_loader))

    L, ab = next(iter(train_loader))     # no labels: colorization has none
    L, ab = L.to(device), ab.to(device)
    print("L :", tuple(L.shape), L.dtype, L.device)
    print("ab:", tuple(ab.shape), ab.dtype, ab.device)
    print("L range :", L.min().item(), "to", L.max().item())
    print("ab range:", ab.min().item(), "to", ab.max().item())

    # Validation images must be identical every time; training images should differ.
    val_ds, train_ds = val_loader.dataset, train_loader.dataset
    same_val = torch.equal(val_ds[0][0], val_ds[0][0])
    same_train = torch.equal(train_ds[0][0], train_ds[0][0])
    print("val image identical on repeat  :", same_val, "(expected True)")
    print("train image identical on repeat:", same_train, "(expected False, random crop/flip)")


# Required on Windows: DataLoader worker processes re-import this file.
if __name__ == "__main__":
    main()
