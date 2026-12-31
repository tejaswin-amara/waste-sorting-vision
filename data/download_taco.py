# DRAFT — UNTESTED
"""Resumable TACO downloader that keeps boxes aligned."""
import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image, ImageOps


def fetch(url, want):
    """Return (bytes, resized), or None if unusable."""
    try:
        response = requests.get(url, timeout=30)
        if response.status_code != 200 or "photo_unavailable" in response.url:
            return None
        with Image.open(io.BytesIO(response.content)) as image:
            image.load()
            if image.size in (want, want[::-1]):
                return response.content, False
            upright = ImageOps.exif_transpose(image)
            width, height = upright.size
            for target in (want, want[::-1]):
                error = abs(width * target[1] - height * target[0])
                if error <= 0.01 * height * target[0]:
                    buffer = io.BytesIO()
                    upright.convert("RGB").resize(target, Image.Resampling.LANCZOS).save(
                        buffer, "JPEG", quality=95)
                    return buffer.getvalue(), True
    except (requests.RequestException, OSError, ValueError, SyntaxError,
            Image.DecompressionBombError):
        return None
    return None


def save_image(root, image, report):
    dest = (root / image["file_name"]).resolve()
    if not dest.is_relative_to(root):
        raise ValueError(f"path escapes dataset root: {image['file_name']}")
    if dest.exists():
        return
    want = (image["width"], image["height"])
    for key in ("flickr_url", "flickr_640_url"):
        result = fetch(image[key], want) if image.get(key) else None
        if result:
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".part")
            part.write_bytes(result[0])
            part.replace(dest)
            if key == "flickr_640_url" or result[1]:
                report["fallback"].append(image["file_name"])
            return
    report["failed"].append(image["file_name"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root.resolve()
    coco = json.loads((root / "annotations.json").read_text(encoding="utf-8"))
    out = root / "download_report.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    report = {"fallback": old.get("fallback", []), "failed": []}
    def one(image):
        part = {"fallback": [], "failed": []}
        save_image(root, image, part)
        return part

    with ThreadPoolExecutor(8) as pool:
        for part in pool.map(one, coco["images"]):
            for key, names in part.items():
                report[key] += names
            out.write_text(json.dumps(report))  # keeps the list if interrupted
    print({key: len(value) for key, value in report.items()})


if __name__ == "__main__":
    main()
