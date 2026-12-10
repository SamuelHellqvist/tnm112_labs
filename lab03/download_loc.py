"""Download photos from a Library of Congress collection via the loc.gov JSON API.

Examples (venv active):
    python download_loc.py --max 5                       # quick test, 5 photos
    python download_loc.py                               # all FSA/OWI color photos (~1,600)
    python download_loc.py --collection fsa-owi-black-and-white-negatives \
        --out data/loc_bw --max 300                      # a few hundred B&W photos

Safe to stop and re-run: files that already exist are skipped.
"""
import argparse
import csv
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

HEADERS = {
    # Browser-style headers (the site returned 403 for a bare script), plus a note saying who we are.
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 student-colorization-project"),
    "Accept": "application/json,text/html;q=0.9,image/jpeg,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def find_results(data):
    """Results list may sit at the top level or inside data['content']."""
    if data.get("results"):
        return data["results"]
    content = data.get("content")
    if isinstance(content, dict) and content.get("results"):
        return content["results"]
    return []


def get(session, url, params=None, stream=False, retries=5):
    """GET with a polite wait-and-retry when the server says 'too many requests'."""
    for _ in range(retries):
        r = session.get(url, params=params, stream=stream, timeout=60)
        if r.status_code == 429:
            try:
                wait = int(r.headers.get("Retry-After", 60))
            except ValueError:
                wait = 60
            print(f"  rate limited (429), waiting {wait}s ...")
            time.sleep(wait)
            continue
        if r.status_code == 403:
            print("403 Forbidden. Response starts with:")
            print(r.text[:500])
        r.raise_for_status()
        return r
    raise RuntimeError(f"Gave up after {retries} tries: {url}")


def pick_image(item, pick):
    """Choose one .jpg URL from the item's image_url list."""
    urls = item.get("image_url") or []
    urls = ["https:" + u if u.startswith("//") else u for u in urls]
    urls = [u.split("#")[0] for u in urls]   # drop '#h=447&w=640' style fragments
    jpgs = [u for u in urls if urlparse(u).path.lower().endswith((".jpg", ".jpeg"))]
    if not jpgs:
        return None, []
    try:
        return jpgs[pick], jpgs
    except IndexError:
        return jpgs[-1], jpgs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--collection", default="fsa-owi-color-photographs")
    p.add_argument("--out", default="data/loc_color")
    p.add_argument("--max", type=int, default=None, help="stop after this many photos")
    p.add_argument("--per-page", type=int, default=100)
    p.add_argument("--pick", type=int, default=-1,
                   help="which .jpg in each item's list: -1 = last (usually largest), 0 = first (smallest)")
    p.add_argument("--delay", type=float, default=1.5, help="seconds between image downloads")
    p.add_argument("--page-delay", type=float, default=6.5,
                   help="seconds between JSON page requests (loc.gov asks for max ~10/min)")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(HEADERS)

    base = f"https://www.loc.gov/collections/{args.collection}/"
    manifest_path = out / "manifest.csv"
    new_manifest = not manifest_path.exists()
    manifest = open(manifest_path, "a", newline="", encoding="utf-8")
    writer = csv.writer(manifest)
    if new_manifest:
        writer.writerow(["file", "title", "item_url", "image_url"])

    saved = skipped = 0
    page = 1
    shown_candidates = False
    seen_ids = set()

    while True:
        print(f"page {page} ...")
        data = get(session, base, params={"fo": "json", "c": args.per_page, "sp": page}).json()
        results = find_results(data)
        if not results:
            print("No results on this page. Keys in response:", list(data.keys()))
            break

        new_ids = {str(it.get("id", "")) for it in results} - seen_ids
        if not new_ids:
            print("This page only repeats items already seen; stopping.")
            break
        seen_ids |= new_ids

        for item in results:
            url, candidates = pick_image(item, args.pick)
            if not url:
                continue
            if not shown_candidates:
                print("Image URLs found for the first item (choose with --pick):")
                for i, u in enumerate(candidates):
                    print(f"  [{i}] {u}")
                shown_candidates = True

            item_id = str(item.get("id", "")).rstrip("/").split("/")[-1]
            name = Path(urlparse(url).path).name
            filename = f"{item_id}_{name}" if item_id else name
            dest = out / filename

            if dest.exists():
                skipped += 1
            else:
                tmp = dest.with_suffix(dest.suffix + ".part")
                with get(session, url, stream=True) as r, open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 16):
                        f.write(chunk)
                tmp.rename(dest)
                writer.writerow([filename, item.get("title", ""), item.get("id", ""), url])
                manifest.flush()
                saved += 1
                print(f"  saved {filename}  (total {saved})")
                time.sleep(args.delay)

            if args.max and saved >= args.max:
                break

        if args.max and saved >= args.max:
            break
        pg = data.get("pagination")
        if isinstance(pg, dict) and not pg.get("next"):
            break   # API says this was the last page; otherwise we stop at an empty/repeated page
        page += 1
        time.sleep(args.page_delay)

    manifest.close()
    print(f"Done. Saved {saved} new files, skipped {skipped} existing. Folder: {out}")


if __name__ == "__main__":
    main()
