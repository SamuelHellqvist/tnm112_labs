# Commands: how to run every file in lab03

All commands are run in the VS Code terminal, **from the `lab03` folder**, with the virtual environment active (the prompt starts with `(.venv)`).

## 0. Every time you open a new terminal

```
cd C:\Users\samue\GitHub\tnm112_labs
.venv\Scripts\Activate.ps1
cd lab03
```

If PowerShell blocks the activation script, run this once in the same terminal first:

```
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

If you see `No module named torch` (or another module), the wrong Python is being used. Check that the prompt starts with `(.venv)`.

## 1. One-time setup

```
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/xpu
pip install scikit-image matplotlib requests
python testRunGPU.py
```

`testRunGPU.py` should print `XPU available: True` and the name of your Intel GPU.

## 2. Getting the data (once)

The list of photos, `loc_color_urls.tsv`, is in the repo. This command downloads the photos into `data/loc_color/`:

```
python download_from_list.py --max 5      # test with 5 photos first
python download_from_list.py              # download everything (about 25 minutes)
```

It is safe to stop with Ctrl+C and run it again. Photos that already exist are skipped.

| Option | Meaning | Default |
|---|---|---|
| `--list` | the list file | `loc_color_urls.tsv` |
| `--out` | output folder | `data/loc_color` |
| `--max` | stop after this many new photos | no limit |
| `--delay` | seconds between photos | 1.5 |

Rebuilding the list from JSON pages saved in the browser (only needed if you change collection):

```
python json_to_list.py                     # reads pages/*.json, writes loc_color_urls.tsv
python json_to_list.py --folder pages --out loc_color_urls.tsv
```

## 3. Train/validation/test split (once)

```
python make_splits.py
```

Writes `splits.json` (64% train, 18% validation, 18% test, seed 42) and prints how many photos each part has and how many are on your disk. Commit `splits.json` so everyone uses the same split. Needed before `data.py` and `train.py`.

## 4. Checks (run these when something looks wrong)

| Command | What it checks | A good result |
|---|---|---|
| `python data.py` | the data pipeline, the GPU, the splits | device `xpu`; `L` is `(32, 1, 256, 256)`; `ab` is `(32, 2, 256, 256)`; the validation image is identical on repeat and the train image is not |
| `python check_lab.py` | the RGB to Lab and back conversion; saves `results/lab_check.png` | a difference below 0.001, and the original and rebuilt pictures look the same |
| `python model.py` | builds the three models, runs a forward and backward pass, prints the GPU memory | output `(8, 2, 256, 256)` for `plain`, `ae` and `unet` |

## 5. Training: `train.py`

First the sanity check. The loss must drop clearly on a single batch:

```
python train.py --overfit
```

Then a normal run (about 1 minute per epoch for the U-Net with batch size 16):

```
python train.py --model unet --epochs 20
```

### All options

| Option | Values | Default | Meaning |
|---|---|---|---|
| `--model` | `plain`, `ae`, `unet` | `unet` | `plain` = convolutions only; `ae` = pooling and upsampling; `unet` = the same with skip connections |
| `--color` | `lab`, `rgb` | `lab` | predict the 2 Lab color channels, or all 3 RGB channels |
| `--epochs` | number | 20 | passes over the training photos |
| `--bs` | number | 16 | batch size. Lower it (8, 4) if you run out of GPU memory |
| `--optimizer` | `adam`, `adamw`, `sgd` | `adam` | the optimizer |
| `--lr` | number | 0.001 | learning rate. For `sgd`, try 0.01 |
| `--momentum` | number | 0.9 | momentum for `sgd` |
| `--beta1` | number | 0.9 | Adam's momentum term (`adam`, `adamw`) |
| `--weight-decay` | number | 0 | regularization, for example 1e-4 |
| `--schedule` | `none`, `cosine` | `none` | `cosine` lowers the learning rate smoothly during the run |
| `--seed` | number | 42 | random seed |
| `--name` | text | model name (plus `_rgb` for RGB runs) | name of the run. **Use a new name for every run**, otherwise the old results are overwritten |
| `--sample-every` | number | 5 | save sample pictures every N epochs |
| `--overfit` | (flag) | off | only the one-batch sanity check |

### Example runs for the report

Change only one thing per run and give each run its own name.

```
python train.py --model unet --epochs 20                                   # baseline (name: unet)
python train.py --model ae --epochs 20                                     # without skip connections
python train.py --model plain --epochs 20                                  # without downsampling
python train.py --model unet --color rgb --epochs 20                       # RGB instead of Lab
python train.py --model unet --optimizer sgd --lr 0.01 --epochs 20 --name unet_sgd
python train.py --model unet --optimizer adamw --weight-decay 1e-4 --epochs 20 --name unet_adamw
python train.py --model unet --lr 3e-4 --schedule cosine --epochs 20 --name unet_lr3e-4_cos
python train.py --model unet --epochs 40 --name unet_40ep                  # longer training
```

### What a run produces

| File | Content |
|---|---|
| `checkpoints/<name>_best.pt` | weights from the epoch with the lowest validation loss |
| `checkpoints/<name>_last.pt` | weights after the last epoch |
| `results/<name>/epochNNN.png` | grid of grayscale input, prediction and true colors |
| `results/<name>/log.csv` | training and validation loss for each epoch |
| `results/<name>/loss.png` | the loss curves, with the grayscale baseline as a dashed line |
| `results/<name>/summary.json` | all settings and the final numbers, for your results table |

In `summary.json`, `val_rgb_mae` and `val_rgb_psnr_db` are measured in RGB space and are comparable between Lab and RGB runs. The plain `best_val_loss` is not comparable between them, because the units differ.

The `.pt` files are not tracked by Git (they are in `.gitignore`).

## 6. Not written yet

`evaluate.py` (final numbers on the test set) and `infer.py` (colorizing old black-and-white photos) are still empty. Use the test set only once, at the very end.

## 7. Common problems

| Message | Cause and fix |
|---|---|
| `No module named torch` | The wrong environment is active. Activate `.venv` (see section 0) and select it as the interpreter in VS Code |
| `splits.json not found` | Run `python make_splits.py` |
| `Image folder not found` | Run `python download_from_list.py` from `lab03` |
| `note: N of M files not found` | Some photos were not downloaded. It is harmless. Run `download_from_list.py` again to fill them in |
| Out of memory on the GPU | Lower the batch size, for example `--bs 8` |
| `UserWarning ... negative Z values` | Harmless clipping notice from the color conversion |
| `can't open file ...` | You are in the wrong folder. `cd` into `lab03`, or give the path, for example `python lab03\train.py` |
| `403 Forbidden` from loc.gov in a script | The Library of Congress JSON listing blocks scripts. Save the pages in the browser instead (see `README.md`) |
| `pip` notice about a new version | Harmless. You can ignore it |
