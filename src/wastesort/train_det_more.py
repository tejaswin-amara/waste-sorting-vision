"""train_det plus TACO unofficial and CLICK boxes, added to training only."""
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import kagglehub
from PIL import Image, ImageOps

from data.audit_and_split import NEAR_BITS, fingerprint
from data.download_taco import save_image
from data.make_calib_set import load_manifest
from wastesort import train_det as det

CACHE = Path("det_cache_extra")
original_splits = det.load_splits


def coco_items(path):
    coco = json.loads(Path(path).read_text())
    boxes = defaultdict(list)
    for ann in coco["annotations"]:
        if ann.get("bbox"):
            boxes[ann["image_id"]].append(ann["bbox"])
    return [(i, boxes[i["id"]]) for i in coco["images"] if boxes[i["id"]]]


def unofficial():
    official = json.loads(Path("raw/TACO/data/annotations.json").read_text())["images"]
    known = {i.get("flickr_url") for i in official} - {None}
    items = [(i, b) for i, b in coco_items("raw/TACO/data/annotations_unofficial.json")
             if i.get("flickr_url") not in known]
    root = Path("raw/TACO_unofficial").resolve()
    root.mkdir(parents=True, exist_ok=True)

    def fetch(pair):
        try:
            save_image(root, pair[0], {"fallback": [], "failed": []})
        except (KeyError, ValueError, OSError):
            pass

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, items))
    return [(root / i["file_name"], i, b) for i, b in items]


def click():
    root = Path(kagglehub.dataset_download("manjitbaishya001/click-trash-dataset"))
    files = {p.name: p for p in root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    out = []
    for path in sorted(root.rglob("single class/annotations/*.json")):
        for info, boxes in coco_items(path):
            name = Path(info["file_name"]).name
            if name in files:
                out.append((files[name], info, boxes))
    return out


def prepare(path, info, boxes, held):
    try:
        sha, dhash = fingerprint(path)
        if sha in held[0] or any((dhash ^ h).bit_count() <= NEAR_BITS for h in held[1]):
            return None
        with Image.open(path) as image:
            upright = ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, SyntaxError):
        return None
    size = (info.get("width"), info.get("height"))
    if upright.size != size:
        return None
    scale = min(1.0, det.SIDE / max(size))
    new = (round(size[0] * scale), round(size[1] * scale))
    sx, sy = new[0] / size[0], new[1] / size[1]
    scaled = [[x * sx, y * sy, (x + w) * sx, (y + h) * sy]
              for x, y, w, h in boxes if w > 1 and h > 1]
    if not scaled:
        return None
    dest = CACHE / f"{sha}.jpg"
    if not dest.exists():
        upright.resize(new).save(dest, quality=95)
    return {"path": str(dest), "id": sha, "size": new, "boxes": scaled}


def load_splits():
    splits, digest = original_splits()
    records = load_manifest(Path("reports/split_manifest.json"))[0]["records"]
    held = ({r["sha256"] for r in records}, [r["dhash"] for r in records])
    CACHE.mkdir(exist_ok=True)
    seen = set()
    for name, source in (("taco_unofficial", unofficial), ("click", click)):
        items = source()
        with ThreadPoolExecutor(4) as pool:
            ready = list(pool.map(lambda item: prepare(*item, held), items))
        kept = []
        for item in ready:
            if item and item["id"] not in seen:
                seen.add(item["id"])
                kept.append(item)
        print(f"{name}: {len(kept)} of {len(items)} images added", flush=True)
        if not kept:
            raise SystemExit(f"nothing loaded from {name}")
        splits["train"] += kept
    return splits, digest


if __name__ == "__main__":
    det.load_splits = load_splits
    det.RUNS = Path("/kaggle/working/runs_det_more")
    sys.argv = [sys.argv[0], "--epochs", "10"]
    det.main()
