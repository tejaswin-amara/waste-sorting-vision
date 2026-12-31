# DRAFT — UNTESTED
"""Single-class FCOS litter detector on TACO train, scored on val."""
import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageOps
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FCOS_ResNet50_FPN_Weights, fcos_resnet50_fpn
from torchvision.transforms.functional import to_tensor

from data.make_calib_set import load_manifest
from wastesort.train_cls import build_scheduler, save, verify

RUNS = Path("/content/drive/MyDrive/wastesort/runs_det")
SIDE = 2000
CACHE = Path(f"det_cache_{SIDE}")


def prepare(info, anns):
    dest = CACHE / f"{info['id']}.jpg"
    size = (info["width"], info["height"])
    scale = min(1.0, SIDE / max(size))
    new = (round(size[0] * scale), round(size[1] * scale))
    if not dest.exists():
        with Image.open(Path("raw/TACO/data") / info["file_name"]) as image:
            upright = ImageOps.exif_transpose(image).convert("RGB")
        if upright.size != size:
            return None
        upright.resize(new).save(dest, quality=95)
    sx, sy = new[0] / size[0], new[1] / size[1]
    boxes = [[x * sx, y * sy, (x + w) * sx, (y + h) * sy]
             for x, y, w, h in (a["bbox"] for a in anns) if w > 1 and h > 1]
    return {"path": str(dest), "id": info["id"], "size": new, "boxes": boxes}


def load_splits():
    manifest, digest = load_manifest(Path("reports/split_manifest.json"))
    rows = [r for r in manifest["records"]
            if r["source"] == "taco" and r["split"] in ("train", "val")]
    verify(rows)
    split_of = {r["rel"].split("/", 1)[1]: r["split"] for r in rows}
    coco = json.loads(Path("raw/TACO/data/annotations.json").read_text())
    anns = defaultdict(list)
    for ann in coco["annotations"]:
        anns[ann["image_id"]].append(ann)
    CACHE.mkdir(exist_ok=True)
    splits, skipped = {"train": [], "val": []}, 0
    for info in coco["images"]:
        if info["file_name"] in split_of:
            item = prepare(info, anns[info["id"]])
            if item:
                splits[split_of[info["file_name"]]].append(item)
            else:
                skipped += 1
    print({k: len(v) for k, v in splits.items()}, "size mismatches:", skipped)
    return splits, digest


def zoom(x, boxes):
    """Random 50-100% crop, so small litter appears larger."""
    height, width = x.shape[-2:]
    part = random.uniform(0.5, 1.0)
    h, w = int(height * part), int(width * part)
    top, left = random.randint(0, height - h), random.randint(0, width - w)
    center = (boxes[:, :2] + boxes[:, 2:]) / 2
    inside = (center >= torch.tensor([left, top])) & (center < torch.tensor([left + w, top + h]))
    boxes = boxes[inside.all(1)] - torch.tensor([left, top, left, top])
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, h)
    big = ((boxes[:, 2:] - boxes[:, :2]) > 1).all(1)
    return x[:, top:top + h, left:left + w], boxes[big]


class Litter(Dataset):
    def __init__(self, samples, train):
        self.samples, self.train = samples, train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        item = self.samples[index]
        with Image.open(item["path"]) as image:
            x = to_tensor(image.convert("RGB"))
        boxes = torch.tensor(item["boxes"], dtype=torch.float32).reshape(-1, 4)
        if self.train and random.random() < 0.5:
            x, boxes = zoom(x, boxes)
        if self.train and random.random() < 0.5:
            x = x.flip(-1)
            boxes[:, [0, 2]] = x.shape[-1] - boxes[:, [2, 0]]
        labels = torch.ones(len(boxes), dtype=torch.int64)
        return x, {"boxes": boxes, "labels": labels, "image_id": item["id"]}


def collate(batch):
    return tuple(zip(*batch))


def build_model():
    model = fcos_resnet50_fpn(weights=FCOS_ResNet50_FPN_Weights.DEFAULT,
                              min_size=800, max_size=1333, score_thresh=0.05)
    head = model.head.classification_head
    head.num_classes = 2
    head.cls_logits = nn.Conv2d(head.cls_logits.in_channels, 2, 3, padding=1)
    nn.init.normal_(head.cls_logits.weight, std=0.01)
    nn.init.constant_(head.cls_logits.bias, -math.log(99))
    return model


def train_epoch(model, loader, state, accum):
    model.train()
    batches, total = iter(loader), 0.0
    steps = len(loader) // accum
    for _ in range(steps):
        state["opt"].zero_grad(set_to_none=True)
        for _ in range(accum):
            images, targets = next(batches)
            images = [i.cuda() for i in images]
            targets = [{k: t[k].cuda() for k in ("boxes", "labels")} for t in targets]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = sum(model(images, targets).values()) / accum
            state["scaler"].scale(loss).backward()
            total += loss.item()
        state["scaler"].unscale_(state["opt"])
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        state["scaler"].step(state["opt"])
        state["scaler"].update()
        state["sched"].step()
    return total / steps


@torch.inference_mode()
def detect(model, loader):
    model.eval()
    found = []
    for images, targets in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            outputs = model([i.cuda() for i in images])
        for target, out in zip(targets, outputs):
            rows = zip(out["boxes"].float().tolist(), out["scores"].float().tolist(),
                       out["labels"].tolist())
            found += [{"image_id": target["image_id"], "category_id": 1, "score": score,
                       "bbox": [x1, y1, x2 - x1, y2 - y1]}
                      for (x1, y1, x2, y2), score, label in rows if label == 1]
    return found


def coco_map(samples, found):
    anns = []
    for item in samples:
        for x1, y1, x2, y2 in item["boxes"]:
            anns.append({"id": len(anns) + 1, "image_id": item["id"], "category_id": 1,
                         "bbox": [x1, y1, x2 - x1, y2 - y1],
                         "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
    truth = COCO()
    truth.dataset = {"info": {}, "annotations": anns,
                     "categories": [{"id": 1, "name": "litter"}],
                     "images": [{"id": s["id"], "width": s["size"][0],
                                 "height": s["size"][1]} for s in samples]}
    truth.createIndex()
    if not found:
        return {"map": 0.0, "map50": 0.0}
    result = COCOeval(truth, truth.loadRes(found), "bbox")
    result.evaluate()
    result.accumulate()
    result.summarize()
    return {"map": float(result.stats[0]), "map50": float(result.stats[1])}


def fit(model, loaders, val, state, args, out):
    ckpt, start, best, history = out / "last.pt", 0, -1.0, []
    if ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        if saved.get("config") != vars(args):
            raise SystemExit(f"{ckpt} used other settings; choose a new folder")
        model.load_state_dict(saved["model"])
        for key in state:
            state[key].load_state_dict(saved[key])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        random.setstate(saved["py_rng"])
        start, best, history = saved["epoch"], saved["best"], saved["history"]
        print("resumed after epoch", start)
    for epoch in range(start, args.epochs):
        loss = train_epoch(model, loaders[0], state, args.accum)
        scored = coco_map(val, detect(model, loaders[1]))
        history.append({"epoch": epoch + 1, "loss": loss, **scored})
        print(f"epoch {epoch + 1}: loss={loss:.4f} mAP50={scored['map50']:.4f} "
              f"mAP50-95={scored['map']:.4f}", flush=True)
        if scored["map50"] > best:
            best = scored["map50"]
            save(out / "best.pt", model.state_dict())
        save(ckpt, {"model": model.state_dict(), "epoch": epoch + 1, "best": best,
                    "config": vars(args),
                    "history": history, "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all(), "py_rng": random.getstate(),
                    **{k: v.state_dict() for k, v in state.items()}})
    return history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    random.seed(42)
    torch.manual_seed(42)
    splits, digest = load_splits()
    train, val = splits["train"], splits["val"]
    if args.limit:
        train, val = train[:args.limit], val[:args.limit]
    loaders = (DataLoader(Litter(train, True), args.batch, shuffle=True, drop_last=True,
                          num_workers=2, collate_fn=collate),
               DataLoader(Litter(val, False), args.batch, num_workers=2, collate_fn=collate))
    model = build_model().cuda()
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad],
                            lr=1e-4, weight_decay=0.05)
    steps = len(loaders[0]) // args.accum
    state = {"opt": opt, "sched": build_scheduler(opt, steps * args.epochs),
             "scaler": torch.amp.GradScaler("cuda")}
    out = RUNS / ("fcos_v2_smoke" if args.limit else "fcos_v2")
    out.mkdir(parents=True, exist_ok=True)
    history = fit(model, loaders, val, state, args, out)
    report = {"model": "fcos_resnet50_fpn", "manifest_sha256": digest,
              "config": vars(args), "effective_batch": args.batch * args.accum, "history": history}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print("saved to", out)


if __name__ == "__main__":
    main()
