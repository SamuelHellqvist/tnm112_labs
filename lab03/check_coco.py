
from io import BytesIO

from datasets import load_dataset
from datasets.utils.file_utils import xopen
from PIL import Image

from data import COCO_REPO


def main():
    stream = load_dataset(
        COCO_REPO,
        split="train",
        streaming=True,
    ).decode(False)

    stream = stream.shuffle(seed=1, buffer_size=500)

    count = 0

    for example in stream:
        image_data = example["image"]
        path = image_data["path"]

        # Extract the path inside the ZIP, before the :: separator
        image_path = path.split("::", 1)[0]

        # Skip metadata and non-image files
        if not image_path.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        try:
            with xopen(path, "rb") as file:
                image_bytes = file.read()

            with Image.open(BytesIO(image_bytes)) as img:
                img.load()
                img = img.convert("RGB")

            count += 1
            print(f"Image {count}: Successfully loaded {img.size}")

            if count >= 5:
                break

        except Exception as error:
            print("Failed:", repr(error))

    print(f"\nSuccessfully loaded {count} images.")


if __name__ == "__main__":
    main()
