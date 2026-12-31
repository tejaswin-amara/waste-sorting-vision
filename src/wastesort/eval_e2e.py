# DRAFT — UNTESTED
"""Tune the detection cut-off and score the whole pipeline on TACO val."""
import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.ops import box_iou

from data.audit_and_split import load_taxonomy, map_label
from data.make_calib_set import load_manifest
from wastesort.pipeline import DRIVE, THRESHOLDS, Pipeline

TACO = Path("raw/TACO/data")


def val_items(bins):
    lookup = load_taxonomy("configs/taxonomy.yaml")
    manifest, _ = load_manifest(Path("reports/split_manifest.json"))
    wanted = {r["rel"].split("/", 1)[1] for r in manifest["records"]
              if r["source"] == "taco" and r["split"] == "val"}
    coco = json.loads((TACO / "annotations.json").read_text())
    names = {c["id"]: map_label(lookup, "taco", c["name"]) for c in coco["categories"]}
    truth = defaultdict(list)
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        truth[ann["image_id"]].append(([x, y, x + w, y + h], bins[names[ann["category_id"]]]))
    return [(i["file_name"], truth[i["id"]]) for i in coco["images"] if i["file_name"] in wanted]


def open_image(name):
    with Image.open(TACO / name) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def match(boxes, truth):
    if not len(boxes) or not truth:
        return []
    iou = box_iou(boxes, torch.tensor([t[0] for t in truth], dtype=torch.float32))
    pairs = []
    for i in range(len(boxes)):
        best = int(iou[i].argmax())
        if iou[i, best] >= 0.5:
            pairs.append((i, best))
            iou[:, best] = 0
    return pairs


def main():
    pipeline = Pipeline()
    bins = {c["name"]: c["bin"] for c in pipeline.classes}
    items = val_items(bins)
    raw = [pipeline.detect(open_image(name)) for name, _ in items]
    total = sum(len(truth) for _, truth in items)
    best = None
    for step in range(3, 15):
        cut = step * 0.05
        chosen = [pipeline.select(*r, cut)[0] for r in raw]
        hits = sum(len(match(b, t)) for b, (_, t) in zip(chosen, items))
        shown = sum(len(b) for b in chosen)
        row = {"det_score": round(cut, 2), "precision": hits / max(shown, 1),
               "recall": hits / total, "f1": 2 * hits / max(shown + total, 1)}
        print(row)
        if best is None or row["f1"] > best[0]["f1"]:
            best = (row, chosen)
    row, chosen = best
    found = right = 0
    for boxes, (name, truth) in zip(chosen, items):
        results = pipeline.classify(open_image(name), boxes)
        for i, j in match(boxes, truth):
            found += 1
            right += results[i]["bin"] == truth[j][1]
    report = {**row, "litter_items": total, "bin_accuracy_when_found": right / max(found, 1),
              "end_to_end_correct_bin": right / total}
    THRESHOLDS.write_text(json.dumps({"det_score": row["det_score"]}))
    (DRIVE / "reports" / "e2e_val.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
