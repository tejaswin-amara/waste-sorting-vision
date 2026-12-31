# DRAFT — UNTESTED
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from data.download_taco import save_image


def one(root, image):
    result = {"fallback": [], "failed": []}
    save_image(root, image, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    root = args.root.resolve()
    coco = json.loads((root / "annotations.json").read_text(encoding="utf-8"))
    out = root / "download_report.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    report = {"fallback": old.get("fallback", []), "failed": []}
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(one, root, image) for image in coco["images"]]
        for done, job in enumerate(as_completed(jobs), 1):
            for key, names in job.result().items():
                report[key] += names
            out.write_text(json.dumps(report))
            if done % 100 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} failed={len(report['failed'])}", flush=True)


if __name__ == "__main__":
    main()
