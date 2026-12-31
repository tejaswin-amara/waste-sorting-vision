# DRAFT — UNTESTED
"""Pick a stratified INT8 calibration set from the train split only."""
import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def load_manifest(path):
    body = path.read_bytes()
    digest = hashlib.sha256(body).hexdigest()
    if digest != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("manifest checksum mismatch")
    return json.loads(body), digest


def select(records, task, size, seed=42):
    """task 'det' uses TACO, stratified by batch; 'cls' uses the rest, by class."""
    buckets = defaultdict(list)
    for rec in sorted(records, key=lambda r: r["rel"]):
        if rec["split"] != "train" or (rec["source"] == "taco") != (task == "det"):
            continue
        key = rec["rel"].split("/")[1] if task == "det" else rec["labels"][0]
        buckets[rec["source"], key].append(rec["rel"])
    rng = random.Random(seed)
    for items in buckets.values():
        rng.shuffle(items)
    chosen = []
    while len(chosen) < size and any(buckets.values()):
        for key in sorted(buckets):
            if buckets[key] and len(chosen) < size:
                chosen.append(buckets[key].pop())
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("reports/split_manifest.json"))
    parser.add_argument("--task", choices=("det", "cls"), required=True)
    parser.add_argument("--size", type=int, default=500)
    args = parser.parse_args()
    manifest, digest = load_manifest(args.manifest)
    files = select(manifest["records"], args.task, args.size)
    out = args.manifest.parent / f"calib_{args.task}.json"
    out.write_text(json.dumps({"manifest_sha256": digest, "files": files}, indent=1))
    print(f"{len(files)} files -> {out}")


if __name__ == "__main__":
    main()
