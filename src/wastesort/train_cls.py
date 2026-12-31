# DRAFT — UNTESTED
"""Train the 8-class crop classifier; validate on val. The test split stays sealed."""
import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torchvision
import yaml
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

from data.audit_and_split import load_taxonomy, map_label
from data.make_calib_set import load_manifest

ROOTS = {"taco": "raw/TACO/data", "trashnet": "raw/trashnet", "kdkd1": "raw/kdkd1"}
NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
TRAIN_TF = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), NORM])
EVAL_TF = T.Compose([T.Resize((224, 224)), T.ToTensor(), NORM])
LR = {"adamw": 3e-4, "sgd": 1e-2, "lion": 3e-5}
PAD = 0.1
CACHE = {}


def source_path(rel):
    source, tail = rel.split("/", 1)
    return Path(ROOTS[source]) / tail


def verify(rows):
    bad = [r["rel"] for r in rows if not source_path(r["rel"]).is_file()
           or hashlib.sha256(source_path(r["rel"]).read_bytes()).hexdigest() != r["sha256"]]
    if bad:
        raise SystemExit(f"{len(bad)} files differ from the manifest, e.g. {bad[:5]}")


def sample(path, label, split, origin, battery):
    return {"path": str(path), "label": label, "split": split,
            "origin": origin, "battery": battery}


def padded(box, width, height):
    """Add context around a box; training and inference must both use this."""
    x1, y1, x2, y2 = box
    dx, dy = PAD * (x2 - x1), PAD * (y2 - y1)
    return (max(0, int(x1 - dx)), max(0, int(y1 - dy)),
            min(width, int(x2 + dx)), min(height, int(y2 + dy)))


def crop_image(info, anns, split, names, ids, lookup, skipped):
    out, todo = [], []
    for ann in anns:
        x, y, w, h = ann["bbox"]
        if min(w, h) < 16:
            skipped["tiny"] += 1
            continue
        dest = Path("crops_p10") / f"{ann['id']}.jpg"
        name = names[ann["category_id"]]
        label = ids[map_label(lookup, "taco", name)]
        out.append(sample(dest, label, split, "taco_crop", name == "Battery"))
        if not dest.exists():
            todo.append((dest, padded((x, y, x + w, y + h), info["width"], info["height"])))
    if todo:
        with Image.open(Path(ROOTS["taco"]) / info["file_name"]) as image:
            upright = ImageOps.exif_transpose(image).convert("RGB")
        if upright.size != (info["width"], info["height"]):
            skipped["size_mismatch_images"] += 1
            return []
        for dest, box in todo:
            crop = upright.crop(box)
            crop.thumbnail((384, 384))
            crop.save(dest, quality=95)
    return out


def taco_crops(rows, ids, lookup):
    coco = json.loads((Path(ROOTS["taco"]) / "annotations.json").read_text())
    names = {c["id"]: c["name"] for c in coco["categories"]}
    splits = {r["rel"].split("/", 1)[1]: r["split"] for r in rows if r["source"] == "taco"}
    anns = defaultdict(list)
    for ann in coco["annotations"]:
        anns[ann["image_id"]].append(ann)
    Path("crops_p10").mkdir(exist_ok=True)
    out, skipped = [], Counter()
    for info in coco["images"]:
        split = splits.get(info["file_name"])
        if split in ("train", "val"):
            out += crop_image(info, anns[info["id"]], split, names, ids, lookup, skipped)
    print("TACO crops:", len(out), "skipped:", dict(skipped))
    return out


def load_samples(ids, lookup):
    manifest, digest = load_manifest(Path("reports/split_manifest.json"))
    rows = [r for r in manifest["records"] if r["split"] in ("train", "val")]
    verify(rows)
    samples = [sample(source_path(r["rel"]), ids[r["labels"][0]], r["split"], "clean",
                      r["source"] == "kdkd1" and r["labels"][0] == "hazardous")
               for r in rows if r["source"] != "taco"]
    return samples + taco_crops(rows, ids, lookup), digest


def decode(path):
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    rgb.thumbnail((1024, 1024))
    return rgb


class Waste(Dataset):
    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform
        new = sorted({s["path"] for s in samples} - CACHE.keys())
        with ThreadPoolExecutor(8) as pool:
            CACHE.update(zip(new, pool.map(decode, new)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        item = self.samples[index]
        return self.transform(CACHE[item["path"]]), item["label"]


def build_model(name, classes):
    model = torchvision.models.get_model(name, weights="DEFAULT")
    last = [k for k, m in model.named_modules() if isinstance(m, nn.Linear)][-1]
    parent, _, child = last.rpartition(".")
    owner = model.get_submodule(parent)
    old = owner.get_submodule(child)
    setattr(owner, child, nn.Linear(old.in_features, classes))
    return model


def build_optimizer(name, params):
    if name == "sgd":
        return torch.optim.SGD(params, lr=LR[name], momentum=0.9, weight_decay=1e-4)
    if name == "lion":
        from lion_pytorch import Lion
        return Lion(params, lr=LR[name], weight_decay=0.1)
    return torch.optim.AdamW(params, lr=LR[name], weight_decay=0.05)


def build_scheduler(optimizer, total):
    warm = max(1, total // 10)
    sched = torch.optim.lr_scheduler
    return sched.SequentialLR(optimizer, [
        sched.LinearLR(optimizer, start_factor=0.1, total_iters=warm),
        sched.CosineAnnealingLR(optimizer, T_max=max(1, total - warm)),
    ], milestones=[warm])


def train_epoch(model, loader, state, loss_fn, accum):
    model.train()
    batches, total = iter(loader), 0.0
    steps = len(loader) // accum
    for _ in range(steps):
        state["opt"].zero_grad(set_to_none=True)
        for _ in range(accum):
            x, y = next(batches)
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(x), y) / accum
            state["scaler"].scale(loss).backward()
            total += loss.item()
        state["scaler"].unscale_(state["opt"])
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        state["scaler"].step(state["opt"])
        state["scaler"].update()
        state["sched"].step()
    return total / steps


def scores(pred, true, names):
    n = len(names)
    matrix = torch.bincount(true * n + pred, minlength=n * n).reshape(n, n).float()
    support, hits = matrix.sum(1), matrix.diag()
    precision = hits / matrix.sum(0).clamp(min=1)
    recall = hits / support.clamp(min=1)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-9)
    present = support > 0
    enough = support >= 10
    return {"n": len(true),
            "macro_f1_10": f1[enough].mean().item() if enough.any() else None,
            "accuracy": (hits.sum() / max(len(true), 1)).item(),
            "macro_f1": f1[present].mean().item() if present.any() else None,
            "recall": {k: recall[i].item() if present[i] else None
                       for i, k in enumerate(names)},
            "support": {k: int(support[i]) for i, k in enumerate(names)}}


@torch.inference_mode()
def evaluate(model, loader, samples, names):
    model.eval()
    preds = []
    for x, _ in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            preds.append(model(x.cuda()).argmax(1).cpu())
    pred = torch.cat(preds)
    true = torch.tensor([s["label"] for s in samples])
    out = {"all": scores(pred, true, names)}
    for origin in ("clean", "taco_crop"):
        mask = torch.tensor([s["origin"] == origin for s in samples])
        out[origin] = scores(pred[mask], true[mask], names)
    battery = torch.tensor([s["battery"] and s["origin"] == "clean" for s in samples])
    out["battery_n"] = int(battery.sum())
    out["battery_recall"] = ((pred[battery] == names.index("hazardous")).float().mean().item()
                             if battery.any() else None)
    return out


def config_of(args):
    return {k: getattr(args, k) for k in ("model", "opt", "epochs", "batch", "accum", "limit")}


def select_score(metrics):
    return sum(metrics[g]["macro_f1_10"] or 0.0 for g in ("clean", "taco_crop")) / 2


def save(path, payload):
    part = path.with_suffix(".part")
    torch.save(payload, part)
    part.replace(path)


def fit(model, loaders, val, names, state, loss_fn, args, out):
    ckpt, start, best, history = out / "last.pt", 0, -1.0, []
    if ckpt.exists():
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        if saved.get("config") != config_of(args):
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
        loss = train_epoch(model, loaders[0], state, loss_fn, args.accum)
        metrics = evaluate(model, loaders[1], val, names)
        score = select_score(metrics)
        history.append({"epoch": epoch + 1, "loss": loss, "val": metrics})
        print(f"epoch {epoch + 1}: loss={loss:.4f} selection_f1={score:.4f}", flush=True)
        if score > best:
            best = score
            save(out / "best.pt", model.state_dict())
        save(ckpt, {"model": model.state_dict(), "epoch": epoch + 1, "best": best,
                    "config": config_of(args),
                    "history": history, "rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all(), "py_rng": random.getstate(),
                    **{k: v.state_dict() for k, v in state.items()}})
    return history


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="efficientnet_b0",
                   choices=("efficientnet_b0", "resnet50", "convnext_tiny", "swin_t"))
    p.add_argument("--opt", default="adamw", choices=tuple(LR))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--limit", type=int, default=0, help="smoke test on a few samples")
    p.add_argument("--runs", type=Path, default=Path("/content/drive/MyDrive/wastesort/runs_v2"))
    return p.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no GPU: switch the Colab runtime to T4")
    random.seed(42)
    torch.manual_seed(42)
    config = yaml.safe_load(Path("configs/taxonomy.yaml").read_text())
    names = [c["name"] for c in sorted(config["classes"], key=lambda c: c["id"])]
    ids = {name: i for i, name in enumerate(names)}
    samples, digest = load_samples(ids, load_taxonomy("configs/taxonomy.yaml"))
    train = [s for s in samples if s["split"] == "train"]
    val = [s for s in samples if s["split"] == "val"]
    if args.limit:
        train = random.sample(train, min(args.limit, len(train)))
        val = random.sample(val, min(args.limit, len(val)))
    strata = Counter((s["origin"], s["label"]) for s in train)
    weights = [strata[s["origin"], s["label"]] ** -0.5 for s in train]
    options = {"num_workers": os.cpu_count(), "pin_memory": True, "persistent_workers": True}
    loaders = (DataLoader(Waste(train, TRAIN_TF), args.batch, drop_last=True,
                          sampler=WeightedRandomSampler(weights, len(train)), **options),
               DataLoader(Waste(val, EVAL_TF), args.batch, **options))
    steps = len(loaders[0]) // args.accum
    if not steps:
        raise SystemExit("too few samples for one optimizer step")
    model = build_model(args.model, len(names)).cuda()
    opt = build_optimizer(args.opt, model.parameters())
    state = {"opt": opt, "sched": build_scheduler(opt, steps * args.epochs),
             "scaler": torch.amp.GradScaler("cuda")}
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    tag = f"{args.model}_{args.opt}" + ("_smoke" if args.limit else "")
    out = args.runs / tag
    out.mkdir(parents=True, exist_ok=True)
    history = fit(model, loaders, val, names, state, loss_fn, args, out)
    report = {"model": args.model, "optimizer": args.opt, "manifest_sha256": digest,
              "config": config_of(args), "effective_batch": args.batch * args.accum, "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(0), "history": history}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print("saved to", out)
    top = max(history, key=lambda r: select_score(r["val"]))["val"]
    for group in ("clean", "taco_crop"):
        print(group, {k: top[group][k] for k in ("accuracy", "macro_f1", "macro_f1_10")})
        print("  recall:", top[group]["recall"])


if __name__ == "__main__":
    main()
