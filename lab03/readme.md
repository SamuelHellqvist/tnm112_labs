# Lab 3: Colorizing old photos with a CNN

A fully convolutional CNN (U-Net style) that takes a grayscale photo and predicts its colors. It is trained on real 1939-1944 color photographs converted to grayscale, and can then be applied to historical black-and-white photos.

This README explains how to get the image data. The photos are **not** stored in this repository (they are about 200 MB), so you download them once with the steps below.

## Dataset

**FSA/OWI Color Photographs**, Library of Congress: Kodachrome color slides taken in the US between 1939 and 1944.

- Collection page: https://www.loc.gov/collections/fsa-owi-color-photographs/
- Rights: each item's record states "No known restrictions on publication." Check the collection's "Rights and Restrictions" page for the current terms before redistributing anything.
- This repo uses **900 photos**. The list in `loc_color_urls.tsv` was built from the first 9 pages (100 items each) of the collection's JSON listing. Pages beyond the 9th could not be loaded, so the list does not cover the whole collection.

## Requirements

- Python 3.10 or newer (developed with 3.13)
- The `requests` package

```
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install requests
```

The model code needs more packages (PyTorch, scikit-image, matplotlib). See "Training" at the end.

## Getting the images (quick way)

The list of image links is already in the repo (`loc_color_urls.tsv`), so you only need to run one script.

1. Clone the repo and go to the lab folder:
   ```
   git clone <this repo's URL>
   cd <repo folder>/lab03
   ```
2. Create and activate the virtual environment and install `requests` (see above).
3. Test with 5 photos:
   ```
   python download_from_list.py --max 5
   ```
   You should see `saved ...jpg` five times. Open a few files in `data/loc_color/` to check that they are color photos.
4. Download everything:
   ```
   python download_from_list.py
   ```
   This takes about 25 minutes, because the script waits 1.5 seconds between photos to be polite to the Library's servers.

Result: about 900 JPEG files (roughly 1,000 px wide) in `lab03/data/loc_color/`.

The script is safe to interrupt (Ctrl+C) and re-run. Files that already exist are skipped, and a photo is only saved once it has fully arrived. If the network drops, it retries automatically. If the server answers "429 too many requests", it waits a minute and continues.

Options: `--list` (path to the list file), `--out` (output folder), `--max` (stop after N photos), `--delay` (seconds between photos).

## Rebuilding the list (optional)

Only needed if you want to regenerate `loc_color_urls.tsv`, for example for a different collection.

The loc.gov JSON listing rejects requests from scripts with a **403 Forbidden** error, even though it opens fine in a normal browser tab. So the pages are saved by hand in the browser:

1. In Chrome, open each of these addresses in turn and save it with Ctrl+S into a folder named `pages/` (inside `lab03`), as `p01.json`, `p02.json`, and so on. Wait at least 10 seconds between pages. The Library asks for no more than about 20 requests per minute.
   ```
   https://www.loc.gov/collections/fsa-owi-color-photographs/?fo=json&c=100&sp=1
   https://www.loc.gov/collections/fsa-owi-color-photographs/?fo=json&c=100&sp=2
   ... and so on (sp=3, sp=4, ...)
   ```
2. Build the list from the saved pages:
   ```
   python json_to_list.py
   ```
   This writes `loc_color_urls.tsv`. Each line has three tab-separated columns: item link, image link, title.
3. Download the images with `python download_from_list.py`, as above.

The images themselves come from `tile.loc.gov`, which accepts scripted downloads. Only the JSON listing is blocked.

## Files in this folder

| File | Purpose |
|---|---|
| `loc_color_urls.tsv` | The 900 photos: item link, image link, title |
| `download_from_list.py` | Downloads the photos in the list into `data/loc_color/` |
| `json_to_list.py` | Builds the list from JSON pages saved from the browser |
| `testRunGPU.py` | Checks that PyTorch can use the Intel GPU (XPU) |
| `data.py`, `model.py`, `train.py`, `evaluate.py`, `infer.py` | The colorization code (work in progress) |
| `data/` | Downloaded photos (not tracked by Git) |
| `results/` | Sample outputs |

## Training

Developed on an Intel Arc 130V GPU with PyTorch's XPU build:

```
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu
pip install scikit-image matplotlib
python testRunGPU.py
```

`testRunGPU.py` should print `XPU available: True`. Without an Intel GPU the code falls back to the CPU, only more slowly.