# DRAFT — UNTESTED
"""Audit raw datasets and write a group-disjoint 70/15/15 split manifest."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image, ImageOps

SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
SUFFIXES = {".jpg", ".jpeg", ".png"}
OOD = "realwaste"
NEAR_BITS = 4  # ponytail: 64-bit dHash, upgrade to embeddings when crops/rotations leak


def load_taxonomy(path):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    lookup = defaultdict(dict)
    for cls in config["classes"]:
        for source in ("taco", "trashnet", "realwaste", "kdkd1"):
            for raw in cls.get(source, []):
                lookup[source][raw.lower()] = cls["name"]
    return dict(lookup)


def map_label(lookup, source, raw):
    try:
        return lookup[source][raw.lower()]
    except KeyError:
        raise ValueError(f"unmapped {source} label: {raw!r}") from None


def record(path, root, source, labels, hint=None):
    rel = f"{source}/{path.relative_to(root).as_posix()}"
    return {"path": path, "rel": rel, "source": source,
            "labels": sorted(set(labels)), "hint": hint}


def image_files(folder):
    return sorted(p for p in Path(folder).glob("*")
                  if p.suffix.lower() in SUFFIXES and not p.name.startswith("._"))


def class_folders(root):
    return sorted(p for p in (root / "dataset-resized").iterdir()
                  if p.is_dir() and not p.name.startswith("."))


def realwaste_label(path):
    match = re.fullmatch(r"(.+?)_\d+", path.stem)
    if not match:
        raise ValueError(f"unexpected RealWaste filename: {path.name}")
    return match[1].replace("_", " ")


def collect_folders(root, source, folders, lookup):
    return [record(p, root, source, [map_label(lookup, source, f.name)])
            for f in folders for p in image_files(f)]


def collect_realwaste(root, lookup):
    return [record(p, root, OOD, [map_label(lookup, OOD, realwaste_label(p))])
            for p in image_files(root)]


def collect_taco(root, lookup):
    coco = json.loads((root / "annotations.json").read_text(encoding="utf-8"))
    names = {c["id"]: map_label(lookup, "taco", c["name"]) for c in coco["categories"]}
    labels = defaultdict(list)
    for ann in coco["annotations"]:
        labels[ann["image_id"]].append(names[ann["category_id"]])
    records = []
    for image in coco["images"]:
        path = (root / image["file_name"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"path escapes dataset root: {image['file_name']}")
        batch = path.relative_to(root).parts[0]
        records.append(record(path, root, "taco", labels[image["id"]], f"taco:{batch}"))
    return records


def fingerprint(path):
    data = path.read_bytes()
    with Image.open(path) as image:
        upright = ImageOps.exif_transpose(image)
        small = upright.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = small.tobytes()
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | (pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    return hashlib.sha256(data).hexdigest(), bits


def audit(records):
    good, missing, corrupt = [], [], []
    for rec in records:
        if not rec["path"].is_file():
            missing.append(rec["rel"])
            continue
        try:
            sha, dhash = fingerprint(rec["path"])
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            corrupt.append(rec["rel"])
            continue
        good.append({**rec, "sha256": sha, "dhash": dhash})
    return good, missing, corrupt


def drop_exact(records):
    by_sha = defaultdict(list)
    for rec in records:
        by_sha[rec["sha256"]].append(rec)
    kept, conflicts = [], []
    for same in by_sha.values():
        if len({tuple(r["labels"]) for r in same}) > 1:
            conflicts += sorted(r["rel"] for r in same)
        else:
            kept.append(min(same, key=lambda r: (r["source"] == OOD, r["rel"])))
    return sorted(kept, key=lambda r: r["rel"]), sorted(conflicts)


def cluster(records):
    parent = list(range(len(records)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    hints = {}
    # ponytail: O(n^2), upgrade to a BK-tree when records exceed ~20k
    for i, rec in enumerate(records):
        if rec["hint"]:
            parent[find(i)] = find(hints.setdefault(rec["hint"], i))
        for j in range(i):
            if (rec["dhash"] ^ records[j]["dhash"]).bit_count() <= NEAR_BITS:
                parent[find(i)] = find(j)
    return [{**rec, "group": find(i)} for i, rec in enumerate(records)]


def stratum(rec):
    return f"{rec['source']}:{'det' if rec['source'] == 'taco' else rec['labels'][0]}"


def assign_splits(records, seed):
    groups = defaultdict(list)
    for rec in records:
        groups[rec["group"]].append(rec)
    totals = Counter(stratum(r) for r in records if r["source"] != OOD)
    order = sorted(groups.values(), key=lambda g: g[0]["rel"])
    random.Random(seed).shuffle(order)
    order.sort(key=len, reverse=True)
    current, out = Counter(), []
    for members in order:
        inside = [r for r in members if r["source"] != OOD]
        ood_split = "excluded" if inside else "ood"
        out += [{**r, "split": ood_split} for r in members if r["source"] == OOD]
        if not inside:
            continue
        need = Counter(stratum(r) for r in inside)
        best = max(SPLITS, key=lambda s: sum(
            n * (SPLITS[s] - current[k, s] / totals[k]) for k, n in need.items()))
        for key, count in need.items():
            current[key, best] += count
        out += [{**r, "split": best} for r in inside]
    return sorted(out, key=lambda r: r["rel"])


def leaks(records):
    used = [r for r in records if r["split"] != "excluded"]
    found = []
    for i, a in enumerate(used):
        for b in used[:i]:
            if a["split"] == b["split"]:
                continue
            linked = (a["sha256"] == b["sha256"] or a["group"] == b["group"]
                      or (a["hint"] and a["hint"] == b["hint"])
                      or (a["dhash"] ^ b["dhash"]).bit_count() <= NEAR_BITS)
            if linked:
                found.append((a["rel"], b["rel"]))
    return found


def build_manifest(records, seed=42):
    good, missing, corrupt = audit(records)
    kept, conflicts = drop_exact(good)
    split = assign_splits(cluster(kept), seed)
    if leaks(split):
        raise RuntimeError("leakage across splits")
    counts = Counter(f"{r['source']}/{r['split']}/{label}"
                     for r in split for label in r["labels"])
    groups = Counter(r["group"] for r in split)
    cls_groups = Counter(r["group"] for r in split if r["source"] != "taco")
    report = {"missing": missing, "corrupt": corrupt,
              "conflicting_duplicates": conflicts,
              "exact_duplicates_dropped": len(good) - len(kept) - len(conflicts),
              "largest_group": max(groups.values(), default=0),
              "largest_cls_group": max(cls_groups.values(), default=0),
              "counts": dict(counts)}
    rows = [{k: v for k, v in r.items() if k != "path"} for r in split]
    return {"seed": seed, "audit": report, "records": rows}


def write_manifest(manifest, out):
    body = json.dumps(manifest, indent=1, sort_keys=True).encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(body)
    out.with_suffix(".sha256").write_text(hashlib.sha256(body).hexdigest())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--taxonomy", default="configs/taxonomy.yaml")
    for name in ("trashnet", "taco", "kdkd1", "realwaste"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("reports/split_manifest.json"))
    args = parser.parse_args()
    lookup = load_taxonomy(args.taxonomy)
    trash, kdkd = args.trashnet.resolve(), args.kdkd1.resolve()
    for folder in ("battery", "biological"):
        if not image_files(kdkd / folder):
            raise SystemExit(f"kdkd1/{folder} is empty or missing")
    sources = [
        collect_folders(trash, "trashnet", class_folders(trash), lookup),
        collect_taco(args.taco.resolve(), lookup),
        collect_folders(kdkd, "kdkd1", [kdkd / "battery", kdkd / "biological"], lookup),
        collect_realwaste(args.realwaste.resolve(), lookup),
    ]
    if not all(sources):
        raise SystemExit("a source is empty; check the dataset paths")
    manifest = build_manifest([r for s in sources for r in s], args.seed)
    write_manifest(manifest, args.out)
    print(json.dumps(manifest["audit"], indent=2))


if __name__ == "__main__":
    main()
