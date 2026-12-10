"""Turn loc.gov JSON pages you saved from your browser into loc_color_urls.tsv.

Usage (venv active, from the folder that contains the 'pages' folder):
    python json_to_list.py
    python json_to_list.py --folder pages --out loc_color_urls.tsv

Then download the images with:  python download_from_list.py
"""
import argparse
import json
from pathlib import Path


def find_results(data):
    if isinstance(data, dict):
        if data.get("results"):
            return data["results"]
        content = data.get("content")
        if isinstance(content, dict) and content.get("results"):
            return content["results"]
    return []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", default="pages")
    p.add_argument("--out", default="loc_color_urls.tsv")
    args = p.parse_args()

    rows = {}
    files = sorted(f for f in Path(args.folder).iterdir() if f.suffix.lower() in {".json", ".txt"})
    if not files:
        print(f"No .json or .txt files found in '{args.folder}'.")
        return

    for f in files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"  skipping {f.name}: not valid JSON ({e})")
            continue
        results = find_results(data)
        added = 0
        for item in results:
            item_id = str(item.get("id", ""))
            urls = [u.split("#")[0] for u in (item.get("image_url") or [])]
            urls = ["https:" + u if u.startswith("//") else u for u in urls]
            jpgs = [u for u in urls if u.lower().endswith((".jpg", ".jpeg"))]
            if item_id and jpgs and item_id not in rows:
                rows[item_id] = (jpgs[-1], " ".join(str(item.get("title", "")).split()))
                added += 1
        print(f"  {f.name}: {len(results)} items, {added} new")

    with open(args.out, "w", encoding="utf-8") as out:
        for item_id, (url, title) in rows.items():
            out.write(f"{item_id}\t{url}\t{title}\n")
    print(f"Wrote {len(rows)} images to {args.out}")


if __name__ == "__main__":
    main()