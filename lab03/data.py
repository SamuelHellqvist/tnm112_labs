import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from lab_utils import rgb_to_lab

IMAGE_SIZE = 256
BATCH_SIZE = 32
NUM_WORKERS = 0  # 0 is the safe setting on Windows (no extra worker processes)

# Paths are built from this file's location, so they work from any terminal folder.
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data" / "loc_color"   # the photos, directly in this folder
SPLITS_FILE = HERE / "splits.json"       # made by make_splits.py

EXTENSIONS = {".jpg", ".jpeg", ".png"}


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


class FlatImageDataset(Dataset):
    """The photos in `filenames`, taken from one folder.

    torchvision's ImageFolder needs one sub-folder per class, and our photos have
    no classes, so we list the files ourselves. Names that are not on this
    computer (a few downloads may be missing) are skipped.

    Each item is (L, target). L is the grayscale input (1 channel).
    color_space="lab": target = ab, the 2 color channels (default)
    color_space="rgb": target = the RGB picture scaled to [-1, 1], 3 channels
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
        L, ab = rgb_to_lab(image)                            # same grayscale input in both modes
        if self.color_space == "lab":
            return L, ab                                     # (1, H, W), (2, H, W)
        return L, image * 2.0 - 1.0                          # (1, H, W), (3, H, W) in [-1, 1]


def get_loaders(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, color_space="lab"):
    """Returns train_loader, val_loader, test_loader built from splits.json."""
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
