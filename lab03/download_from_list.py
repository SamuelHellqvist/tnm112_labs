"""Download images listed in a tab-separated file (item_url <TAB> image_url <TAB> title).

Usage (venv active, from the folder that contains the .tsv):
    python download_from_list.py --max 5          # test with 5 images
    python download_from_list.py                  # everything in the list

Safe to stop and re-run: files that already exist are skipped.
"""
import argparse
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 student-colorization-project"),
    "Accept": "image/jpeg,image/*;q=0.9,*/*;q=0.8",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--list", default="loc_color_urls.tsv")
    p.add_argument("--out", default="data/loc_color")
    p.add_argument("--max", type=int, default=None)
    p.add_argument("--delay", type=float, default=1.5, help="seconds between downloads")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(HEADERS)

    rows = []
    with open(args.list, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1].startswith("http"):
                rows.append(parts)
    print(f"{len(rows)} images in the list")

    saved = skipped = 0
    consecutive_fail = 0
    for parts in rows:
        item_url, img_url = parts[0], parts[1]
        item_id = item_url.rstrip("/").split("/")[-1]
        dest = out / f"{item_id}_{Path(urlparse(img_url).path).name}"
        if dest.exists():
            skipped += 1
            continue

        ok = False
        r = None
        for attempt in range(5):
            try:
                r = session.get(img_url, timeout=60)
            except requests.exceptions.RequestException as e:
                # dropped connection, timeout, etc.: wait a bit and try again
                wait = 5 * (attempt + 1)
                print(f"  network error ({type(e).__name__}), retrying in {wait}s ...")
                time.sleep(wait)
                continue
            if r.status_code == 429:
                print("  rate limited (429), waiting 60s ...")
                time.sleep(60)
                continue
            if r.status_code == 200:
                ok = True
            else:
                print(f"  HTTP {r.status_code} for {img_url}")
                print("  response starts with:", r.text[:200].replace("\n", " "))
            break

        if not ok:
            consecutive_fail += 1
            if consecutive_fail >= 3:
                print("Three failures in a row, stopping. Paste the messages above into the chat.")
                break
            continue
        consecutive_fail = 0

        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(r.content)
        tmp.rename(dest)
        saved += 1
        print(f"  saved {dest.name}  (total {saved})")
        if args.max and saved >= args.max:
            break
        time.sleep(args.delay)

    print(f"Done. Saved {saved} new files, skipped {skipped} existing. Folder: {out}")


if __name__ == "__main__":
    main()